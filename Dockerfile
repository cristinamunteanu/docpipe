# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so code changes don't invalidate this layer
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[openai]"

COPY alembic.ini ./
COPY alembic ./alembic

RUN useradd --create-home --uid 1000 docpipe \
    && mkdir -p /app/uploads \
    && chown -R docpipe:docpipe /app
USER docpipe

EXPOSE 8000

CMD ["uvicorn", "docpipe.api:app", "--host", "0.0.0.0", "--port", "8000"]
