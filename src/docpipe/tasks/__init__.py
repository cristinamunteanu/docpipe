"""Celery task definitions for the docpipe pipeline."""

from __future__ import annotations

from sqlalchemy import create_engine

from docpipe.config import get_settings
from docpipe.models import PipelineOutcome
from docpipe.pipeline import build_adapter, run_pipeline
from docpipe.worker import celery_app


@celery_app.task(
    name="docpipe.tasks.run_pipeline_task",
    bind=True,
    acks_late=True,
    max_retries=0,   # orchestrator handles retries via quarantine; Celery just runs once
)
def run_pipeline_task(
    self,  # noqa: ANN001 — Celery bound task, type is celery.Task
    source: str,
    *,
    schema_name: str,
    schema_version: str = "1.0",
    confidence_threshold: float = 0.75,
) -> dict:
    """Run the full pipeline for one document and return the outcome as a dict.

    Celery serialises return values to JSON, so PipelineOutcome is converted to
    a plain dict before returning. The task never raises — all pipeline failures
    are captured inside run_pipeline and returned as status='failed'.
    """
    settings = get_settings()
    engine = create_engine(
        str(settings.db.url),
        pool_size=2,
        max_overflow=0,
    )
    adapter = build_adapter(settings)

    try:
        outcome: PipelineOutcome = run_pipeline(
            source,
            schema_name=schema_name,
            schema_version=schema_version,
            engine=engine,
            adapter=adapter,
            confidence_threshold=confidence_threshold,
        )
        return {
            "document_id": str(outcome.document_id),
            "status": outcome.status.value,
            "content_hash": outcome.content_hash,
            "error_type": outcome.error_type.value if outcome.error_type else None,
            "error_message": outcome.error_message,
        }
    finally:
        engine.dispose()
