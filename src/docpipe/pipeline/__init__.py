"""Pipeline orchestrator — runs one document through every stage end to end.

Chains ingestion → routing → extraction → transformation → validation → storage.
Known failures in the first four stages are caught, recorded via
``storage.quarantine_failure``, and reported as ``PipelineStatus.FAILED`` — no
layer exception escapes ``run_pipeline``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from sqlalchemy import Engine, select

from docpipe.config import Settings
from docpipe.extraction import extract
from docpipe.ingestion import IngestError, ingest
from docpipe.llm.base import LLMAdapter
from docpipe.models import (
    ExtractionError,
    PipelineOutcome,
    PipelineStatus,
    RoutingError,
)
from docpipe.routing import route
from docpipe.storage import quarantine_failure, store
from docpipe.storage.tables import financial_records
from docpipe.transformation import transform
from docpipe.validation import validate

__all__ = ["run_pipeline", "build_adapter"]


def build_adapter(settings: Settings) -> LLMAdapter:
    """Construct the LLM adapter for the configured provider.

    V1 supports the ``openai`` provider only; any other value raises
    NotImplementedError.
    """
    provider = settings.llm.provider
    if provider == "openai":
        from docpipe.llm import OpenAIAdapter

        return OpenAIAdapter(model=settings.llm.model, max_retries=settings.llm.max_retries)
    raise NotImplementedError(
        f"LLM provider '{provider}' is not supported in V1 (only 'openai')"
    )


def _make_duplicate_checker(engine: Engine) -> Callable[[str], bool]:
    """Return a callable reporting whether a financial_records row exists for a content hash."""

    def _checker(content_hash: str) -> bool:
        with engine.connect() as conn:
            row = conn.execute(
                select(financial_records.c.id).where(
                    financial_records.c.content_hash == content_hash
                )
            ).first()
        return row is not None

    return _checker


def run_pipeline(
    source: str | Path,
    *,
    schema_name: str,
    schema_version: str,
    engine: Engine,
    adapter: LLMAdapter,
    confidence_threshold: float = 0.75,
) -> PipelineOutcome:
    """Run one document through the full pipeline and return its terminal outcome.

    ``schema_name`` / ``schema_version`` must be registered in the schema and
    prompt registries. A document whose content hash already has a stored
    financial record short-circuits to ``PipelineStatus.DUPLICATE`` before
    extraction. Ingestion, routing, and extraction/transformation errors are
    recorded and returned as ``PipelineStatus.FAILED``.
    """
    fallback_id = uuid4()
    seen_hash: str | None = None

    duplicate_checker = _make_duplicate_checker(engine)

    def _tracking_checker(content_hash: str) -> bool:
        nonlocal seen_hash
        seen_hash = content_hash
        return duplicate_checker(content_hash)

    try:
        record = ingest(source, duplicate_checker=_tracking_checker)
    except IngestError as exc:
        quarantine_failure(
            document_id=fallback_id,
            content_hash=None,
            schema_name=schema_name,
            schema_version=schema_version,
            error_type=exc.error_type,
            error_message=str(exc),
            engine=engine,
        )
        return PipelineOutcome(
            document_id=fallback_id,
            status=PipelineStatus.FAILED,
            error_type=exc.error_type,
            error_message=str(exc),
        )

    if record is None:
        return PipelineOutcome(
            document_id=fallback_id,
            status=PipelineStatus.DUPLICATE,
            content_hash=seen_hash,
        )

    try:
        routing = route(record, schema_name=schema_name, schema_version=schema_version)
        extracted = extract(record, routing)
        result = transform(extracted, routing, adapter)
    except (RoutingError, ExtractionError) as exc:
        quarantine_failure(
            document_id=record.id,
            content_hash=record.content_hash,
            schema_name=schema_name,
            schema_version=schema_version,
            error_type=exc.error_type,
            error_message=str(exc),
            engine=engine,
        )
        return PipelineOutcome(
            document_id=record.id,
            status=PipelineStatus.FAILED,
            content_hash=record.content_hash,
            error_type=exc.error_type,
            error_message=str(exc),
        )

    report = validate(result)
    outcome = store(
        result,
        report,
        record,
        engine=engine,
        confidence_threshold=confidence_threshold,
    )
    return PipelineOutcome(
        document_id=record.id,
        status=PipelineStatus(outcome),
        content_hash=record.content_hash,
    )
