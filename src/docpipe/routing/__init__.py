"""Document Router — maps a DocumentRecord's MIME type to a RoutingDecision."""

from __future__ import annotations

from docpipe.models import (
    DocumentRecord,
    ErrorType,
    ExtractionMethod,
    RoutingDecision,
    RoutingError,
)

__all__ = ["route", "RoutingError"]

# MIME types that are supported in V1 and their corresponding extraction backends.
_MIME_TO_BACKEND: dict[str, ExtractionMethod] = {
    "application/pdf": ExtractionMethod.PDFPLUMBER,
    "text/html": ExtractionMethod.HTML,
    "application/xhtml+xml": ExtractionMethod.HTML,
}

# MIME types that are recognised but not yet implemented — give a clear error.
_KNOWN_UNSUPPORTED: frozenset[str] = frozenset(
    {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.ms-excel",
    }
)


def route(
    record: DocumentRecord,
    *,
    schema_name: str,
    schema_version: str,
) -> RoutingDecision:
    """Select an extraction backend for a document based on its MIME type.

    The caller supplies ``schema_name`` and ``schema_version`` explicitly
    because V1 does not auto-classify document types — the caller knows
    what kind of document is being processed.

    Raises ``RoutingError`` for unsupported or unrecognised MIME types.
    """
    mime = record.mime_type

    backend = _MIME_TO_BACKEND.get(mime)
    if backend is not None:
        return RoutingDecision(
            document_id=record.id,
            extraction_backend=backend,
            schema_name=schema_name,
            schema_version=schema_version,
        )

    if mime in _KNOWN_UNSUPPORTED:
        raise RoutingError(
            f"MIME type '{mime}' is recognised but not yet supported in V1",
            error_type=ErrorType.UNSUPPORTED_FORMAT,
            document_id=record.id,
        )

    raise RoutingError(
        f"No extraction backend for MIME type: '{mime}'",
        error_type=ErrorType.UNSUPPORTED_FORMAT,
        document_id=record.id,
    )
