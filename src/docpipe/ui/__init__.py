"""Review UI — Jinja2 web interface for inspecting and actioning quarantine records."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine

from docpipe.storage.tables import financial_records, quarantine

_TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

router = APIRouter(prefix="/review", include_in_schema=False)

_PAGE_SIZE = 20


def _engine(request: Request) -> Engine:
    """Return the shared SQLAlchemy engine from app state."""
    return request.app.state.engine


# ---------------------------------------------------------------------------
# GET /review — list quarantine records
# ---------------------------------------------------------------------------


@router.get("", response_class=HTMLResponse)
def review_list(
    request: Request,
    offset: int = 0,
    flash: str | None = None,
    flash_type: str = "ok",
    engine: Engine = Depends(_engine),
) -> HTMLResponse:
    """Render the quarantine review page with paginated records."""
    with engine.connect() as conn:
        total: int = conn.execute(
            select(func.count()).select_from(quarantine)
        ).scalar_one()

        rows = conn.execute(
            select(quarantine)
            .order_by(quarantine.c.quarantined_at.desc())
            .limit(_PAGE_SIZE)
            .offset(offset)
        ).mappings().all()

    return templates.TemplateResponse(
        request,
        "review.html",
        context={
            "rows": rows,
            "total": total,
            "limit": _PAGE_SIZE,
            "offset": offset,
            "flash": flash,
            "flash_type": flash_type,
        },
    )


# ---------------------------------------------------------------------------
# POST /review/{id}/approve — move to financial_records
# ---------------------------------------------------------------------------


@router.post("/{record_id}/approve")
def review_approve(
    record_id: UUID,
    engine: Engine = Depends(_engine),
) -> RedirectResponse:
    """Move a quarantine record to financial_records if it has extracted data.

    Records that failed before extraction (no raw_llm_response) cannot be
    approved and redirect back with an error flash.
    """
    with engine.begin() as conn:
        row = conn.execute(
            select(quarantine).where(quarantine.c.id == record_id)
        ).mappings().first()

        if row is None:
            return RedirectResponse(
                "/review?flash=Record+not+found&flash_type=err", status_code=303
            )

        if not row.get("raw_llm_response"):
            return RedirectResponse(
                "/review?flash=Cannot+approve+early-stage+failure+(no+extracted+data)"
                "&flash_type=err",
                status_code=303,
            )

        try:
            extracted_data = json.loads(row["raw_llm_response"])
        except (json.JSONDecodeError, TypeError):
            extracted_data = {"raw": row["raw_llm_response"]}

        now = datetime.now(tz=UTC)
        conn.execute(
            pg_insert(financial_records)
            .values(
                id=uuid4(),
                content_hash=row["content_hash"],
                schema_name=row["schema_name"],
                schema_version=row["schema_version"],
                document_id=row["document_id"],
                extracted_data=extracted_data,
                provider=None,
                model_used=None,
                input_tokens=None,
                output_tokens=None,
                confidence_score=row["confidence_score"] or 0.0,
                human_approved=True,
                stored_at=now,
            )
            .on_conflict_do_update(
                constraint="uq_record_key",
                set_={
                    "stored_at": now,
                    "confidence_score": row["confidence_score"] or 0.0,
                    "human_approved": True,
                },
            )
        )
        conn.execute(quarantine.delete().where(quarantine.c.id == record_id))

    return RedirectResponse(
        "/review?flash=Record+approved+and+moved+to+financial_records&flash_type=ok",
        status_code=303,
    )


# ---------------------------------------------------------------------------
# POST /review/{id}/discard — permanently delete
# ---------------------------------------------------------------------------


@router.post("/{record_id}/discard")
def review_discard(
    record_id: UUID,
    engine: Engine = Depends(_engine),
) -> RedirectResponse:
    """Permanently delete a quarantine record."""
    with engine.begin() as conn:
        result = conn.execute(
            quarantine.delete().where(quarantine.c.id == record_id)
        )

    if result.rowcount == 0:
        return RedirectResponse(
            "/review?flash=Record+not+found&flash_type=err", status_code=303
        )

    return RedirectResponse(
        "/review?flash=Record+discarded&flash_type=ok", status_code=303
    )
