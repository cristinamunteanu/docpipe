"""Unit tests for src/docpipe/api/ (DB and pipeline are mocked)."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from docpipe.api import create_app
from docpipe.api.routes import _adapter, _engine, _threshold
from docpipe.models import ErrorType, PipelineOutcome, PipelineStatus

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_engine() -> MagicMock:
    """A mock SQLAlchemy engine whose connections return empty result sets."""
    engine = MagicMock()
    conn_ctx = engine.connect.return_value.__enter__.return_value
    # Default: mappings().first() → None, mappings().all() → [], scalar_one() → 0
    conn_ctx.execute.return_value.mappings.return_value.first.return_value = None
    conn_ctx.execute.return_value.mappings.return_value.all.return_value = []
    conn_ctx.execute.return_value.scalar_one.return_value = 0
    return engine


@pytest.fixture()
def mock_adapter() -> MagicMock:
    """A mock LLM adapter (never called directly by the API layer)."""
    return MagicMock()


@pytest.fixture()
def client(mock_engine: MagicMock, mock_adapter: MagicMock) -> TestClient:
    """TestClient with engine, adapter, and threshold injected via overrides."""
    app = create_app()
    app.dependency_overrides[_engine] = lambda: mock_engine
    app.dependency_overrides[_adapter] = lambda: mock_adapter
    app.dependency_overrides[_threshold] = lambda: 0.75
    return TestClient(app, raise_server_exceptions=True)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def test_health_returns_200(client: TestClient) -> None:
    """GET /api/health returns 200 and status ok."""
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# POST /api/runs
# ---------------------------------------------------------------------------


def test_submit_run_stored(client: TestClient) -> None:
    """POST /api/runs returns 200 with status='stored' on successful extraction."""
    doc_id = uuid4()
    outcome = PipelineOutcome(
        document_id=doc_id,
        status=PipelineStatus.STORED,
        content_hash="a" * 64,
    )
    with patch("docpipe.api.routes.run_pipeline", return_value=outcome):
        response = client.post(
            "/api/runs",
            json={"source": "/tmp/report.pdf", "schema_name": "income_statement"},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "stored"
    assert data["document_id"] == str(doc_id)
    assert data["content_hash"] == "a" * 64


def test_submit_run_quarantined(client: TestClient) -> None:
    """POST /api/runs returns status='quarantined' for low-confidence extractions."""
    outcome = PipelineOutcome(
        document_id=uuid4(),
        status=PipelineStatus.QUARANTINED,
        content_hash="b" * 64,
    )
    with patch("docpipe.api.routes.run_pipeline", return_value=outcome):
        response = client.post(
            "/api/runs",
            json={"source": "/tmp/report.pdf", "schema_name": "balance_sheet"},
        )
    assert response.status_code == 200
    assert response.json()["status"] == "quarantined"


def test_submit_run_duplicate(client: TestClient) -> None:
    """POST /api/runs returns status='duplicate' for already-processed documents."""
    outcome = PipelineOutcome(
        document_id=uuid4(),
        status=PipelineStatus.DUPLICATE,
        content_hash="c" * 64,
    )
    with patch("docpipe.api.routes.run_pipeline", return_value=outcome):
        response = client.post(
            "/api/runs",
            json={"source": "/tmp/report.pdf", "schema_name": "invoice"},
        )
    assert response.status_code == 200
    assert response.json()["status"] == "duplicate"


def test_submit_run_failed(client: TestClient) -> None:
    """POST /api/runs returns status='failed' and error details on pipeline error."""
    outcome = PipelineOutcome(
        document_id=uuid4(),
        status=PipelineStatus.FAILED,
        error_type=ErrorType.CORRUPT_FILE,
        error_message="File too small",
    )
    with patch("docpipe.api.routes.run_pipeline", return_value=outcome):
        response = client.post(
            "/api/runs",
            json={"source": "/tmp/bad.pdf", "schema_name": "income_statement"},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "failed"
    assert data["error_type"] == "corrupt_file"
    assert "too small" in data["error_message"]


def test_submit_run_missing_source_returns_422(client: TestClient) -> None:
    """POST /api/runs with missing required fields returns 422 Unprocessable Entity."""
    response = client.post("/api/runs", json={"schema_name": "income_statement"})
    assert response.status_code == 422


def test_submit_run_missing_schema_name_returns_422(client: TestClient) -> None:
    """POST /api/runs without schema_name returns 422."""
    response = client.post("/api/runs", json={"source": "/tmp/file.pdf"})
    assert response.status_code == 422


def test_submit_run_default_schema_version(client: TestClient) -> None:
    """POST /api/runs uses '1.0' as the default schema_version."""
    outcome = PipelineOutcome(
        document_id=uuid4(),
        status=PipelineStatus.STORED,
        content_hash="d" * 64,
    )
    with patch("docpipe.api.routes.run_pipeline", return_value=outcome) as mock_run:
        client.post(
            "/api/runs",
            json={"source": "/tmp/report.pdf", "schema_name": "invoice"},
        )
    call_kwargs = mock_run.call_args.kwargs
    assert call_kwargs["schema_version"] == "1.0"


# ---------------------------------------------------------------------------
# GET /api/runs/{run_id}
# ---------------------------------------------------------------------------


def test_get_run_not_found(client: TestClient) -> None:
    """GET /api/runs/{id} returns 404 for an unknown run UUID."""
    response = client.get(f"/api/runs/{uuid4()}")
    assert response.status_code == 404


def test_get_run_found(client: TestClient, mock_engine: MagicMock) -> None:
    """GET /api/runs/{id} returns the pipeline_run row when it exists."""
    run_id = uuid4()
    doc_id = uuid4()
    now = datetime.now(tz=UTC)
    mock_row = {
        "id": run_id,
        "document_id": doc_id,
        "schema_name": "income_statement",
        "outcome": "stored",
        "confidence_score": 0.88,
        "ran_at": now,
    }
    conn_ctx = mock_engine.connect.return_value.__enter__.return_value
    conn_ctx.execute.return_value.mappings.return_value.first.return_value = mock_row

    response = client.get(f"/api/runs/{run_id}")
    assert response.status_code == 200
    data = response.json()
    assert data["outcome"] == "stored"
    assert data["schema_name"] == "income_statement"


# ---------------------------------------------------------------------------
# GET /api/records
# ---------------------------------------------------------------------------


def test_list_records_empty(client: TestClient) -> None:
    """GET /api/records returns an empty paged response when no records exist."""
    response = client.get("/api/records")
    assert response.status_code == 200
    data = response.json()
    assert data["items"] == []
    assert data["total"] == 0


def test_list_records_with_results(client: TestClient, mock_engine: MagicMock) -> None:
    """GET /api/records returns stored records with pagination metadata."""
    now = datetime.now(tz=UTC)
    mock_rows = [
        {
            "id": uuid4(),
            "content_hash": "a" * 64,
            "schema_name": "income_statement",
            "schema_version": "1.0",
            "confidence_score": 0.91,
            "stored_at": now,
        }
    ]
    conn_ctx = mock_engine.connect.return_value.__enter__.return_value
    conn_ctx.execute.return_value.mappings.return_value.all.return_value = mock_rows
    conn_ctx.execute.return_value.scalar_one.return_value = 1

    response = client.get("/api/records")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 1
    assert len(data["items"]) == 1
    assert data["items"][0]["schema_name"] == "income_statement"


def test_list_records_limit_and_offset(client: TestClient) -> None:
    """GET /api/records accepts limit and offset query params."""
    response = client.get("/api/records?limit=5&offset=10")
    assert response.status_code == 200
    data = response.json()
    assert data["limit"] == 5
    assert data["offset"] == 10


def test_list_records_invalid_limit_returns_422(client: TestClient) -> None:
    """GET /api/records with limit > 100 returns 422."""
    response = client.get("/api/records?limit=200")
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /api/quarantine
# ---------------------------------------------------------------------------


def test_list_quarantine_empty(client: TestClient) -> None:
    """GET /api/quarantine returns an empty paged response when nothing is quarantined."""
    response = client.get("/api/quarantine")
    assert response.status_code == 200
    assert response.json()["items"] == []


def test_list_quarantine_with_results(client: TestClient, mock_engine: MagicMock) -> None:
    """GET /api/quarantine returns quarantine rows."""
    now = datetime.now(tz=UTC)
    mock_rows = [
        {
            "id": uuid4(),
            "document_id": uuid4(),
            "schema_name": "balance_sheet",
            "confidence_score": 0.4,
            "error_type": None,
            "quarantined_at": now,
        }
    ]
    conn_ctx = mock_engine.connect.return_value.__enter__.return_value
    conn_ctx.execute.return_value.mappings.return_value.all.return_value = mock_rows
    conn_ctx.execute.return_value.scalar_one.return_value = 1

    response = client.get("/api/quarantine")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 1
    assert data["items"][0]["schema_name"] == "balance_sheet"
