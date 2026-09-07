"""FastAPI route handlers for the docpipe REST API."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from docpipe.api.schemas import (
    PagedResponse,
    PipelineRunItem,
    QuarantineItem,
    RecordItem,
    RunRequest,
    RunResponse,
)
from docpipe.llm.base import LLMAdapter
from docpipe.pipeline import run_pipeline
from docpipe.storage.tables import financial_records, pipeline_runs, quarantine

router = APIRouter(prefix="/api")


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


def _engine(request: Request) -> Engine:
    """Return the shared SQLAlchemy engine from app state."""
    return request.app.state.engine


def _adapter(request: Request) -> LLMAdapter:
    """Return the shared LLM adapter from app state."""
    return request.app.state.adapter


def _threshold(request: Request) -> float:
    """Return the configured confidence threshold from app state."""
    return request.app.state.settings.pipeline.confidence_threshold


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@router.get("/health")
def health() -> dict:
    """Liveness check — returns 200 when the API process is running."""
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Pipeline runs
# ---------------------------------------------------------------------------


@router.post("/runs", response_model=RunResponse)
def submit_run(
    body: RunRequest,
    engine: Engine = Depends(_engine),
    adapter: LLMAdapter = Depends(_adapter),
    threshold: float = Depends(_threshold),
) -> RunResponse:
    """Run the full pipeline on one document and return the outcome.

    Blocks until all stages complete. The result is stored in financial_records
    or quarantine depending on validation outcome and confidence score.
    """
    outcome = run_pipeline(
        body.source,
        schema_name=body.schema_name,
        schema_version=body.schema_version,
        engine=engine,
        adapter=adapter,
        confidence_threshold=threshold,
    )
    return RunResponse(
        document_id=outcome.document_id,
        status=outcome.status.value,
        content_hash=outcome.content_hash,
        error_type=outcome.error_type.value if outcome.error_type else None,
        error_message=outcome.error_message,
    )


@router.get("/runs/{run_id}", response_model=PipelineRunItem)
def get_run(
    run_id: UUID,
    engine: Engine = Depends(_engine),
) -> PipelineRunItem:
    """Fetch a single pipeline_runs row by its UUID."""
    with engine.connect() as conn:
        row = conn.execute(
            select(pipeline_runs).where(pipeline_runs.c.id == run_id)
        ).mappings().first()

    if row is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    return PipelineRunItem(
        id=row["id"],
        document_id=row["document_id"],
        schema_name=row["schema_name"],
        outcome=row["outcome"],
        confidence_score=row["confidence_score"],
        ran_at=row["ran_at"],
    )


# ---------------------------------------------------------------------------
# Financial records
# ---------------------------------------------------------------------------


@router.get("/records", response_model=PagedResponse)
def list_records(
    schema_name: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    engine: Engine = Depends(_engine),
) -> PagedResponse:
    """List stored financial records, optionally filtered by schema_name."""
    with engine.connect() as conn:
        base = select(financial_records)
        if schema_name:
            base = base.where(financial_records.c.schema_name == schema_name)

        total = conn.execute(
            select(func.count()).select_from(base.subquery())
        ).scalar_one()

        rows = conn.execute(
            base.order_by(financial_records.c.stored_at.desc())
            .limit(limit)
            .offset(offset)
        ).mappings().all()

    items = [
        RecordItem(
            id=r["id"],
            content_hash=r["content_hash"],
            schema_name=r["schema_name"],
            schema_version=r["schema_version"],
            confidence_score=r["confidence_score"],
            stored_at=r["stored_at"],
        )
        for r in rows
    ]
    return PagedResponse(items=items, total=total, limit=limit, offset=offset)


# ---------------------------------------------------------------------------
# Quarantine
# ---------------------------------------------------------------------------


@router.get("/quarantine", response_model=PagedResponse)
def list_quarantine(
    schema_name: str | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    engine: Engine = Depends(_engine),
) -> PagedResponse:
    """List quarantine entries for human review."""
    with engine.connect() as conn:
        base = select(quarantine)
        if schema_name:
            base = base.where(quarantine.c.schema_name == schema_name)

        total = conn.execute(
            select(func.count()).select_from(base.subquery())
        ).scalar_one()

        rows = conn.execute(
            base.order_by(quarantine.c.quarantined_at.desc())
            .limit(limit)
            .offset(offset)
        ).mappings().all()

    items = [
        QuarantineItem(
            id=r["id"],
            document_id=r["document_id"],
            schema_name=r["schema_name"],
            confidence_score=r["confidence_score"],
            error_type=r.get("error_type"),
            quarantined_at=r["quarantined_at"],
        )
        for r in rows
    ]
    return PagedResponse(items=items, total=total, limit=limit, offset=offset)
