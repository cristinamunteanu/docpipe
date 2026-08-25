"""Ingestion layer — reads a document from a source and returns a DocumentRecord."""

from __future__ import annotations

import hashlib
import mimetypes
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from docpipe.models import DocumentRecord, ErrorType

# Files smaller than this are likely error pages, not real documents.
_MIN_FILE_SIZE = 512

# Magic-byte signatures for common document types.
_MAGIC_BYTES: list[tuple[bytes, str]] = [
    (b"%PDF", "application/pdf"),
    (b"PK\x03\x04", "application/zip"),  # ZIP-based formats (DOCX, XLSX, etc.)
    (b"\xd0\xcf\x11\xe0", "application/msword"),  # Legacy OLE compound (DOC, XLS)
]

_DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)
_XLSX_MIME = (
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

_UNSUPPORTED_SCHEMES = ("s3://", "http://", "https://", "ftp://")


class IngestError(Exception):
    """Raised for unrecoverable problems during ingestion."""

    def __init__(
        self, message: str, *, error_type: ErrorType, source_uri: str
    ) -> None:
        """Attach structured metadata so the orchestrator can route to quarantine."""
        super().__init__(message)
        self.error_type = error_type
        self.source_uri = source_uri


def detect_mime(raw_bytes: bytes, filename: str = "") -> str:
    """Detect MIME type from magic bytes, with a filename-extension fallback.

    Magic-byte detection takes precedence over extension. ZIP-based formats
    (DOCX, XLSX) are refined by extension after the PK header is matched.
    Falls back to ``application/octet-stream`` when nothing matches.
    """
    for magic, mime in _MAGIC_BYTES:
        if raw_bytes.startswith(magic):
            if mime == "application/zip":
                lower = filename.lower()
                if lower.endswith(".docx"):
                    return _DOCX_MIME
                if lower.endswith(".xlsx"):
                    return _XLSX_MIME
            return mime

    head = raw_bytes[:512].lower()
    if b"<html" in head or b"<!doctype html" in head:
        return "text/html"

    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def read_source(source: str | Path) -> tuple[bytes, str]:
    """Read raw bytes from a local filesystem path.

    Returns a ``(raw_bytes, source_uri)`` tuple.
    Raises ``IngestError`` for unsupported URI schemes, missing files, or
    read failures.
    """
    source_str = str(source)

    for scheme in _UNSUPPORTED_SCHEMES:
        if source_str.startswith(scheme):
            raise IngestError(
                f"URI scheme not supported in V1 (filesystem only): {source_str}",
                error_type=ErrorType.UNSUPPORTED_FORMAT,
                source_uri=source_str,
            )

    path = Path(source)

    if not path.exists():
        raise IngestError(
            f"File not found: {source_str}",
            error_type=ErrorType.CORRUPT_FILE,
            source_uri=source_str,
        )
    if not path.is_file():
        raise IngestError(
            f"Source is not a regular file: {source_str}",
            error_type=ErrorType.CORRUPT_FILE,
            source_uri=source_str,
        )

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise IngestError(
            f"Failed to read file: {exc}",
            error_type=ErrorType.CORRUPT_FILE,
            source_uri=source_str,
        ) from exc

    return raw_bytes, source_str


def ingest(
    source: str | Path,
    *,
    duplicate_checker: Callable[[str], bool] | None = None,
) -> DocumentRecord | None:
    """Ingest a document from a local path, returning a DocumentRecord or None.

    Args:
        source: Filesystem path to the document.
        duplicate_checker: Optional callable that takes a ``content_hash`` and
            returns ``True`` if a successful pipeline run already exists for
            that hash. When ``True``, ingest returns ``None`` without
            re-processing. Pass ``None`` to skip the duplicate check entirely.

    Returns:
        A ``DocumentRecord`` for new or previously-failed documents, or
        ``None`` if the document is a known-good duplicate.

    Raises:
        IngestError: For unsupported source types or unrecoverable read
            failures. The orchestrator should catch this and write to the
            quarantine table.
    """
    raw_bytes, source_uri = read_source(source)

    if len(raw_bytes) < _MIN_FILE_SIZE:
        raise IngestError(
            f"File too small ({len(raw_bytes)} bytes) — likely an error page: {source_uri}",
            error_type=ErrorType.CORRUPT_FILE,
            source_uri=source_uri,
        )

    content_hash = hashlib.sha256(raw_bytes).hexdigest()

    if duplicate_checker is not None and duplicate_checker(content_hash):
        return None

    mime_type = detect_mime(raw_bytes, filename=Path(source_uri).name)
    ingested_at = datetime.now(tz=UTC).isoformat()

    return DocumentRecord(
        source_uri=source_uri,
        content_hash=content_hash,
        raw_bytes=raw_bytes,
        mime_type=mime_type,
        ingested_at=ingested_at,
    )
