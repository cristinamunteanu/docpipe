"""Storage layer — idempotent persistence to PostgreSQL.

Routing logic:
  passed=True  AND confidence >= threshold  →  financial_records  (upsert)
  passed=False OR  confidence <  threshold  →  quarantine          (insert)
  already present in financial_records      →  duplicate           (skip)

Every attempt is appended to pipeline_runs regardless of outcome.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from sqlalchemy import Engine, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from docpipe.models import DocumentRecord, TransformResult, ValidationReport
from docpipe.storage.tables import financial_records, pipeline_runs, quarantine

__all__ = ["store"]

Outcome = Literal["stored", "quarantined", "duplicate"]


def store(
    result: TransformResult,
    report: ValidationReport,
    record: DocumentRecord,
    *,
    engine: Engine,
    confidence_threshold: float = 0.75,
) -> Outcome:
    """Persist a validated extraction result and return the routing outcome.

    Uses a single transaction so pipeline_runs is always written even if the
    financial_records upsert fails.
    """
    now = datetime.now(tz=UTC)

    with engine.begin() as conn:
        # Duplicate check: same content processed with the same schema version.
        existing = conn.execute(
            select(financial_records.c.id).where(
                financial_records.c.content_hash == record.content_hash,
                financial_records.c.schema_name == result.schema_name,
                financial_records.c.schema_version == result.schema_version,
            )
        ).first()

        if existing is not None:
            outcome: Outcome = "duplicate"

        elif report.passed and report.confidence_score >= confidence_threshold:
            conn.execute(
                pg_insert(financial_records)
                .values(
                    id=uuid4(),
                    content_hash=record.content_hash,
                    schema_name=result.schema_name,
                    schema_version=result.schema_version,
                    document_id=result.document_id,
                    extracted_data=result.parsed_model.model_dump(),
                    provider=result.provider,
                    model_used=result.model_used,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    confidence_score=report.confidence_score,
                    stored_at=now,
                )
                .on_conflict_do_update(
                    constraint="uq_record_key",
                    set_={"stored_at": now, "confidence_score": report.confidence_score},
                )
            )
            outcome = "stored"

        else:
            conn.execute(
                quarantine.insert().values(
                    id=uuid4(),
                    document_id=result.document_id,
                    content_hash=record.content_hash,
                    schema_name=result.schema_name,
                    schema_version=result.schema_version,
                    raw_llm_response=result.raw_llm_response,
                    violations=[v.model_dump() for v in report.violations],
                    confidence_score=report.confidence_score,
                    quarantined_at=now,
                )
            )
            outcome = "quarantined"

        # Append to pipeline_runs — never skipped, never updated.
        conn.execute(
            pipeline_runs.insert().values(
                id=uuid4(),
                document_id=result.document_id,
                content_hash=record.content_hash,
                schema_name=result.schema_name,
                schema_version=result.schema_version,
                prompt_name=result.prompt_name,
                prompt_version=result.prompt_version,
                provider=result.provider,
                model_used=result.model_used,
                stop_reason=str(result.stop_reason),
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                transform_latency_ms=result.transform_latency_ms,
                confidence_score=report.confidence_score,
                outcome=outcome,
                ran_at=now,
            )
        )

    return outcome
