"""Request and response Pydantic models for the REST API."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class RunRequest(BaseModel):
    """Body for POST /api/runs."""

    source: str = Field(description="Absolute path or URI of the document to process.")
    schema_name: str = Field(description="Target extraction schema (e.g. 'income_statement').")
    schema_version: str = Field(default="1.0", description="Schema version to use.")


class RunResponse(BaseModel):
    """Response from POST /api/runs — task enqueued, not yet complete."""

    task_id: str
    task_status: str = "pending"


class UploadRunResponse(RunResponse):
    """Response from POST /api/runs/upload — file stored and task enqueued."""

    filename: str
    size_bytes: int


class TaskResultResponse(BaseModel):
    """Response from GET /api/runs/{task_id} once a task has completed."""

    task_id: str
    task_status: str           # pending | started | success | failure
    document_id: UUID | None = None
    status: str | None = None  # stored | quarantined | duplicate | failed
    content_hash: str | None = None
    error_type: str | None = None
    error_message: str | None = None


class PipelineRunItem(BaseModel):
    """One row from pipeline_runs."""

    id: UUID
    document_id: UUID
    schema_name: str | None
    outcome: str
    confidence_score: float | None
    ran_at: datetime


class RecordItem(BaseModel):
    """One row from financial_records."""

    id: UUID
    content_hash: str
    schema_name: str
    schema_version: str
    confidence_score: float
    stored_at: datetime


class QuarantineItem(BaseModel):
    """One row from the quarantine table."""

    id: UUID
    document_id: UUID
    schema_name: str | None
    confidence_score: float | None
    error_type: str | None
    quarantined_at: datetime


class PagedResponse(BaseModel):
    """Generic paginated list wrapper."""

    items: list
    total: int
    limit: int
    offset: int
