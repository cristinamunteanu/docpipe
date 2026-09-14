"""FastAPI application factory for the docpipe REST API."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from sqlalchemy import create_engine

from docpipe.api.routes import router
from docpipe.config import get_settings
from docpipe.pipeline import build_adapter
from docpipe.ui import router as review_router

limiter = Limiter(key_func=get_remote_address, default_limits=["60/minute"])


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create shared resources on startup and dispose them on shutdown."""
    settings = get_settings()
    app.state.settings = settings
    app.state.engine = create_engine(
        str(settings.db.url),
        pool_size=settings.db.pool_size,
        max_overflow=settings.db.max_overflow,
    )
    app.state.adapter = build_adapter(settings)
    yield
    app.state.engine.dispose()


def create_app() -> FastAPI:
    """Construct and return the FastAPI application.

    Mounts the API router, attaches the rate limiter, and wires the lifespan
    context so the DB engine and LLM adapter are shared across requests.
    """
    app = FastAPI(
        title="docpipe",
        description="Unstructured Financial Document ETL Engine",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.include_router(router)
    app.include_router(review_router)
    return app


app = create_app()
