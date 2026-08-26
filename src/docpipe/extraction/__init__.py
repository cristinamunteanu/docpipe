"""Extraction layer — converts raw document bytes into LLM-ready text."""

from __future__ import annotations

from docpipe.extraction.backends import html as _html
from docpipe.extraction.backends import pdfplumber as _pdfplumber
from docpipe.extraction.backends import pypdf as _pypdf
from docpipe.models import (
    DocumentRecord,
    ErrorType,
    ExtractedDocument,
    ExtractionError,
    ExtractionMethod,
    PageContent,
    RoutingDecision,
)

__all__ = ["extract", "ExtractionError"]


def extract(record: DocumentRecord, routing: RoutingDecision) -> ExtractedDocument:
    """Extract text from a document, routing to the backend named in routing.

    For pdfplumber failures that are not password-related, automatically
    falls back to pypdf and records a warning on the result.

    Returns an ``ExtractedDocument`` with ``full_text`` and ``extraction_hash``
    computed automatically. Raises ``ExtractionError`` for unrecoverable
    failures (password-protected, corrupt, unsupported backend).
    """
    backend = routing.extraction_backend
    pages: list[PageContent]
    warnings: list[str]

    if backend == ExtractionMethod.HTML:
        pages, warnings = _html.extract(record.raw_bytes, record.id)

    elif backend == ExtractionMethod.PYPDF:
        pages, warnings = _pypdf.extract(record.raw_bytes, record.id)

    elif backend == ExtractionMethod.PDFPLUMBER:
        try:
            pages, warnings = _pdfplumber.extract(record.raw_bytes, record.id)
        except ExtractionError as exc:
            if exc.error_type == ErrorType.PASSWORD_PROTECTED:
                raise
            # Non-critical pdfplumber failure — retry with pypdf.
            pages, warnings = _pypdf.extract(record.raw_bytes, record.id)
            warnings = ["pdfplumber_failed_fell_back_to_pypdf"] + warnings

    else:
        raise ExtractionError(
            f"Extraction backend not implemented in V1: {backend}",
            error_type=ErrorType.UNSUPPORTED_FORMAT,
            document_id=record.id,
        )

    return ExtractedDocument(
        document_id=record.id,
        pages=pages,
        extraction_method=backend,
        extraction_warnings=warnings,
    )
