"""SQLAlchemy Core table definitions for the three pipeline tables.

These are plain Table objects (no ORM) — SQLAlchemy Core is used for all
batch writes to keep per-row overhead low.
"""

from __future__ import annotations

from sqlalchemy import Column as C
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID

metadata = MetaData()

financial_records = Table(
    "financial_records",
    metadata,
    C("id", UUID(as_uuid=True), primary_key=True),
    C("content_hash", String(64), nullable=False),
    C("schema_name", String(64), nullable=False),
    C("schema_version", String(16), nullable=False),
    C("document_id", UUID(as_uuid=True), nullable=False),
    C("extracted_data", JSONB, nullable=False),
    C("provider", String(64)),
    C("model_used", String(128)),
    C("input_tokens", Integer),
    C("output_tokens", Integer),
    C("confidence_score", Float, nullable=False),
    C("human_approved", Boolean, nullable=False, server_default="false"),
    C("stored_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("content_hash", "schema_name", "schema_version", name="uq_record_key"),
)

pipeline_runs = Table(
    "pipeline_runs",
    metadata,
    C("id", UUID(as_uuid=True), primary_key=True),
    C("document_id", UUID(as_uuid=True), nullable=False),
    C("content_hash", String(64)),
    C("schema_name", String(64)),
    C("schema_version", String(16)),
    C("prompt_name", String(128)),
    C("prompt_version", String(16)),
    C("provider", String(64)),
    C("model_used", String(128)),
    C("stop_reason", String(32)),
    C("input_tokens", Integer),
    C("output_tokens", Integer),
    C("transform_latency_ms", Integer),
    C("confidence_score", Float),
    # "stored" | "quarantined" | "duplicate" | "failed"
    C("outcome", String(16), nullable=False),
    C("ran_at", DateTime(timezone=True), nullable=False),
)

quarantine = Table(
    "quarantine",
    metadata,
    C("id", UUID(as_uuid=True), primary_key=True),
    C("document_id", UUID(as_uuid=True), nullable=False),
    C("content_hash", String(64)),
    C("schema_name", String(64)),
    C("schema_version", String(16)),
    C("raw_llm_response", Text),
    C("violations", JSONB),
    C("confidence_score", Float),
    # Set for early-stage failures (ingestion / routing / extraction) that have
    # no TransformResult; null for validation-driven quarantine.
    C("error_type", String(32)),
    C("error_message", Text),
    C("quarantined_at", DateTime(timezone=True), nullable=False),
)
