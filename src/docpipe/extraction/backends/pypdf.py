"""PDF extraction backend using pypdf — faster but loses table layout."""

from __future__ import annotations

from io import BytesIO
from uuid import UUID

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from docpipe.models import ErrorType, ExtractionError, PageContent


def extract(raw_bytes: bytes, document_id: UUID) -> tuple[list[PageContent], list[str]]:
    """Extract text page-by-page from a PDF using pypdf.

    Returns ``(pages, warnings)``. Raises ``ExtractionError`` for
    encrypted or unreadable files.
    """
    try:
        reader = PdfReader(BytesIO(raw_bytes))
    except PdfReadError as exc:
        raise ExtractionError(
            f"pypdf could not read PDF: {exc}",
            error_type=ErrorType.CORRUPT_FILE,
            document_id=document_id,
        ) from exc

    if reader.is_encrypted:
        raise ExtractionError(
            "PDF is password-protected",
            error_type=ErrorType.PASSWORD_PROTECTED,
            document_id=document_id,
        )

    pages = [
        PageContent(
            page_number=i,
            text=page.extract_text() or "",
        )
        for i, page in enumerate(reader.pages, start=1)
    ]

    if not pages:
        raise ExtractionError(
            "PDF contains no pages",
            error_type=ErrorType.CORRUPT_FILE,
            document_id=document_id,
        )

    return pages, []
