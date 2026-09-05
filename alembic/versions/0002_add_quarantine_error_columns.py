"""Add error_type and error_message columns to quarantine.

These hold structured failure detail for documents that fail before a
TransformResult exists (ingestion, routing, or extraction errors).

Revision ID: 0002
Revises: 0001
Create Date: 2026-09-04
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the two nullable error columns to quarantine."""
    op.add_column("quarantine", sa.Column("error_type", sa.String(32), nullable=True))
    op.add_column("quarantine", sa.Column("error_message", sa.Text, nullable=True))


def downgrade() -> None:
    """Drop the error columns from quarantine."""
    op.drop_column("quarantine", "error_message")
    op.drop_column("quarantine", "error_type")
