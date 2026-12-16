"""FastAPI route handlers for the docpipe REST API."""

from __future__ import annotations

import re
from pathlib import Path
from uuid import UUID, uuid4

from celery.result import AsyncResult
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from docpipe.api.schemas import (
    PagedResponse,
    PipelineRunItem,
    QuarantineItem,
    RecordItem,
    RunRequest,
    RunResponse,
    TaskResultResponse,
    UploadRunResponse,
)
from docpipe.config import PipelineSettings
from docpipe.llm.base import LLMAdapter
from docpipe.storage.tables import financial_records, pipeline_runs, quarantine
from docpipe.tasks import run_pipeline_task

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


def _pipeline_settings(request: Request) -> PipelineSettings:
    """Return the pipeline settings (upload dir, size limit) from app state."""
    return request.app.state.settings.pipeline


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
    threshold: float = Depends(_threshold),
) -> RunResponse:
    """Enqueue a pipeline run for one document and return the Celery task ID.

    The response is immediate — poll GET /api/runs/{task_id} to check progress.
    """
    task = run_pipeline_task.delay(
        body.source,
        schema_name=body.schema_name,
        schema_version=body.schema_version,
        confidence_threshold=threshold,
    )
    return RunResponse(task_id=task.id, task_status="pending")


_ALLOWED_UPLOAD_SUFFIXES = {".pdf", ".html", ".htm"}
_CHUNK_SIZE = 1024 * 1024


def _safe_filename(name: str) -> str:
    """Strip any directory part and unsafe characters from a client-supplied filename."""
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")
    return cleaned or "document"


@router.post("/runs/upload", response_model=UploadRunResponse, status_code=202)
def upload_run(
    file: UploadFile = File(description="PDF or HTML document to process."),
    schema_name: str = Form(description="Target extraction schema (e.g. 'invoice')."),
    schema_version: str = Form(default="1.0"),
    threshold: float = Depends(_threshold),
    pipeline_settings: PipelineSettings = Depends(_pipeline_settings),
) -> UploadRunResponse:
    """Upload a document and enqueue a pipeline run for it.

    The file is saved under the shared upload directory so the Celery worker can
    read it, then processed exactly like POST /api/runs.
    """
    filename = _safe_filename(file.filename or "")
    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_UPLOAD_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{suffix or 'none'}'. Allowed: .pdf, .html, .htm",
        )

    upload_dir = Path(pipeline_settings.upload_dir).resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = upload_dir / f"{uuid4().hex}_{filename}"
    max_bytes = pipeline_settings.max_upload_mb * 1024 * 1024

    written = 0
    try:
        with destination.open("wb") as out:
            while chunk := file.file.read(_CHUNK_SIZE):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the {pipeline_settings.max_upload_mb} MB limit",
                    )
                out.write(chunk)
    except HTTPException:
        destination.unlink(missing_ok=True)
        raise

    if written == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    task = run_pipeline_task.delay(
        str(destination),
        schema_name=schema_name,
        schema_version=schema_version,
        confidence_threshold=threshold,
    )
    return UploadRunResponse(
        task_id=task.id, task_status="pending", filename=filename, size_bytes=written
    )


@router.get("/runs/{task_id}", response_model=TaskResultResponse)
def get_run(task_id: str) -> TaskResultResponse:
    """Poll the status of an enqueued pipeline run.

    While the task is running returns task_status='pending' or 'started'.
    Once complete returns task_status='success' or 'failure' with the full
    pipeline outcome fields populated.
    """
    result = AsyncResult(task_id, app=run_pipeline_task.app)
    state = result.state.lower()  # PENDING → pending, SUCCESS → success, etc.

    if state in ("pending", "started", "retry"):
        return TaskResultResponse(task_id=task_id, task_status=state)

    if state == "failure":
        return TaskResultResponse(
            task_id=task_id,
            task_status="failure",
            error_message=str(result.result),
        )

    # SUCCESS — result is the dict returned by run_pipeline_task
    payload: dict = result.result
    doc_id = payload.get("document_id")
    return TaskResultResponse(
        task_id=task_id,
        task_status="success",
        document_id=UUID(doc_id) if doc_id else None,
        status=payload.get("status"),
        content_hash=payload.get("content_hash"),
        error_type=payload.get("error_type"),
        error_message=payload.get("error_message"),
    )


@router.get("/runs/{task_id}/pipeline-run", response_model=PipelineRunItem)
def get_pipeline_run_record(
    task_id: str,
    engine: Engine = Depends(_engine),
) -> PipelineRunItem:
    """Fetch the pipeline_runs DB row associated with a completed task.

    Returns 404 if the task is still running or if no DB row was written.
    """
    result = AsyncResult(task_id, app=run_pipeline_task.app)
    if result.state != "SUCCESS":
        raise HTTPException(status_code=404, detail="Task not yet complete")

    payload: dict = result.result
    doc_id = payload.get("document_id")
    if not doc_id:
        raise HTTPException(status_code=404, detail="No document_id in task result")

    with engine.connect() as conn:
        row = conn.execute(
            select(pipeline_runs).where(
                pipeline_runs.c.document_id == UUID(doc_id)
            )
        ).mappings().first()

    if row is None:
        raise HTTPException(status_code=404, detail="pipeline_runs row not found")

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
