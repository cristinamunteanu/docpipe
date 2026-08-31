"""Create pipeline tables: financial_records, pipeline_runs, quarantine.

Revision ID: 0001
Revises:
Create Date: 2026-08-31
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create all three pipeline tables."""
    op.create_table(
        "financial_records",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("schema_name", sa.String(64), nullable=False),
        sa.Column("schema_version", sa.String(16), nullable=False),
        sa.Column("document_id", UUID(as_uuid=True), nullable=False),
        sa.Column("extracted_data", JSONB, nullable=False),
        sa.Column("provider", sa.String(64)),
        sa.Column("model_used", sa.String(128)),
        sa.Column("input_tokens", sa.Integer),
        sa.Column("output_tokens", sa.Integer),
        sa.Column("confidence_score", sa.Float, nullable=False),
        sa.Column("stored_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "content_hash", "schema_name", "schema_version", name="uq_record_key"
        ),
    )

    op.create_table(
        "pipeline_runs",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("document_id", UUID(as_uuid=True), nullable=False),
        sa.Column("content_hash", sa.String(64)),
        sa.Column("schema_name", sa.String(64)),
        sa.Column("schema_version", sa.String(16)),
        sa.Column("prompt_name", sa.String(128)),
        sa.Column("prompt_version", sa.String(16)),
        sa.Column("provider", sa.String(64)),
        sa.Column("model_used", sa.String(128)),
        sa.Column("stop_reason", sa.String(32)),
        sa.Column("input_tokens", sa.Integer),
        sa.Column("output_tokens", sa.Integer),
        sa.Column("transform_latency_ms", sa.Integer),
        sa.Column("confidence_score", sa.Float),
        sa.Column("outcome", sa.String(16), nullable=False),
        sa.Column("ran_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "quarantine",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("document_id", UUID(as_uuid=True), nullable=False),
        sa.Column("content_hash", sa.String(64)),
        sa.Column("schema_name", sa.String(64)),
        sa.Column("schema_version", sa.String(16)),
        sa.Column("raw_llm_response", sa.Text),
        sa.Column("violations", JSONB),
        sa.Column("confidence_score", sa.Float),
        sa.Column("quarantined_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    """Drop all three pipeline tables."""
    op.drop_table("quarantine")
    op.drop_table("pipeline_runs")
    op.drop_table("financial_records")
