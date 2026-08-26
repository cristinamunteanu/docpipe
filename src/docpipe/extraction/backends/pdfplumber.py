"""PDF extraction backend using pdfplumber — preserves table structure and layout."""

from __future__ import annotations

from io import BytesIO
from uuid import UUID

import pdfplumber

from docpipe.models import ErrorType, ExtractionError, PageContent

# Average characters per page below this threshold indicates a scanned PDF.
_LOW_TEXT_DENSITY_CHARS_PER_PAGE = 50


def extract(raw_bytes: bytes, document_id: UUID) -> tuple[list[PageContent], list[str]]:
    """Extract text page-by-page from a PDF using pdfplumber.

    Returns ``(pages, warnings)``. Raises ``ExtractionError`` for
    password-protected or unreadable files.
    """
    warnings: list[str] = []

    try:
        with pdfplumber.open(BytesIO(raw_bytes)) as pdf:
            pages = [
                PageContent(
                    page_number=i,
                    text=page.extract_text() or "",
                )
                for i, page in enumerate(pdf.pages, start=1)
            ]
    except ExtractionError:
        raise
    except Exception as exc:
        msg = str(exc).lower()
        if any(kw in msg for kw in ("password", "encrypt", "incorrect")):
            raise ExtractionError(
                f"PDF is password-protected: {exc}",
                error_type=ErrorType.PASSWORD_PROTECTED,
                document_id=document_id,
            ) from exc
        raise ExtractionError(
            f"pdfplumber could not read PDF: {exc}",
            error_type=ErrorType.CORRUPT_FILE,
            document_id=document_id,
        ) from exc

    if not pages:
        raise ExtractionError(
            "PDF contains no pages",
            error_type=ErrorType.CORRUPT_FILE,
            document_id=document_id,
        )

    avg_chars = sum(len(p.text) for p in pages) / len(pages)
    if avg_chars < _LOW_TEXT_DENSITY_CHARS_PER_PAGE:
        warnings.append(
            f"low_text_density: avg {avg_chars:.0f} chars/page"
            " — document may be scanned; consider vision backend"
        )

    return pages, warnings
