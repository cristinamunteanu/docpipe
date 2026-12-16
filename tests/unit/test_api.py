"""Unit tests for src/docpipe/api/ (Celery tasks and DB are mocked)."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from docpipe.api import create_app
from docpipe.api.routes import _adapter, _engine, _pipeline_settings, _threshold
from docpipe.config import PipelineSettings

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_engine() -> MagicMock:
    """A mock SQLAlchemy engine whose connections return empty result sets."""
    engine = MagicMock()
    conn_ctx = engine.connect.return_value.__enter__.return_value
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
# POST /api/runs  (async — enqueues a Celery task)
# ---------------------------------------------------------------------------


def test_submit_run_returns_task_id(client: TestClient) -> None:
    """POST /api/runs enqueues a task and returns task_id with status='pending'."""
    mock_task = MagicMock()
    mock_task.id = "test-task-id-123"

    with patch("docpipe.api.routes.run_pipeline_task") as mock_celery_task:
        mock_celery_task.delay.return_value = mock_task
        response = client.post(
            "/api/runs",
            json={"source": "/tmp/report.pdf", "schema_name": "income_statement"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["task_id"] == "test-task-id-123"
    assert data["task_status"] == "pending"


def test_submit_run_missing_source_returns_422(client: TestClient) -> None:
    """POST /api/runs with missing source returns 422 Unprocessable Entity."""
    response = client.post("/api/runs", json={"schema_name": "income_statement"})
    assert response.status_code == 422


def test_submit_run_missing_schema_name_returns_422(client: TestClient) -> None:
    """POST /api/runs without schema_name returns 422."""
    response = client.post("/api/runs", json={"source": "/tmp/file.pdf"})
    assert response.status_code == 422


def test_submit_run_passes_threshold_to_task(client: TestClient) -> None:
    """POST /api/runs forwards the confidence threshold to the Celery task."""
    mock_task = MagicMock()
    mock_task.id = "abc"

    with patch("docpipe.api.routes.run_pipeline_task") as mock_celery_task:
        mock_celery_task.delay.return_value = mock_task
        client.post(
            "/api/runs",
            json={"source": "/tmp/report.pdf", "schema_name": "invoice"},
        )

    call_kwargs = mock_celery_task.delay.call_args.kwargs
    assert call_kwargs["confidence_threshold"] == 0.75


def test_submit_run_default_schema_version(client: TestClient) -> None:
    """POST /api/runs uses '1.0' as the default schema_version."""
    mock_task = MagicMock()
    mock_task.id = "abc"

    with patch("docpipe.api.routes.run_pipeline_task") as mock_celery_task:
        mock_celery_task.delay.return_value = mock_task
        client.post(
            "/api/runs",
            json={"source": "/tmp/report.pdf", "schema_name": "invoice"},
        )

    call_kwargs = mock_celery_task.delay.call_args.kwargs
    assert call_kwargs["schema_version"] == "1.0"


# ---------------------------------------------------------------------------
# GET /api/runs/{task_id}  (poll Celery result)
# ---------------------------------------------------------------------------


def _mock_async_result(state: str, result=None) -> MagicMock:
    """Build a mock AsyncResult for the given Celery task state."""
    mock = MagicMock()
    mock.state = state
    mock.result = result
    return mock


def test_get_run_pending(client: TestClient) -> None:
    """GET /api/runs/{task_id} returns task_status='pending' for an in-flight task."""
    with patch(
        "docpipe.api.routes.AsyncResult",
        return_value=_mock_async_result("PENDING"),
    ):
        response = client.get("/api/runs/some-task-id")

    assert response.status_code == 200
    assert response.json()["task_status"] == "pending"


def test_get_run_started(client: TestClient) -> None:
    """GET /api/runs/{task_id} returns task_status='started' while the worker is active."""
    with patch(
        "docpipe.api.routes.AsyncResult",
        return_value=_mock_async_result("STARTED"),
    ):
        response = client.get("/api/runs/some-task-id")

    assert response.status_code == 200
    assert response.json()["task_status"] == "started"


def test_get_run_success(client: TestClient) -> None:
    """GET /api/runs/{task_id} returns full pipeline outcome on SUCCESS."""
    doc_id = uuid4()
    payload = {
        "document_id": str(doc_id),
        "status": "stored",
        "content_hash": "a" * 64,
        "error_type": None,
        "error_message": None,
    }
    with patch(
        "docpipe.api.routes.AsyncResult",
        return_value=_mock_async_result("SUCCESS", result=payload),
    ):
        response = client.get("/api/runs/some-task-id")

    assert response.status_code == 200
    data = response.json()
    assert data["task_status"] == "success"
    assert data["status"] == "stored"
    assert data["document_id"] == str(doc_id)
    assert data["content_hash"] == "a" * 64


def test_get_run_failure(client: TestClient) -> None:
    """GET /api/runs/{task_id} returns task_status='failure' with error_message."""
    with patch(
        "docpipe.api.routes.AsyncResult",
        return_value=_mock_async_result("FAILURE", result=RuntimeError("boom")),
    ):
        response = client.get("/api/runs/some-task-id")

    assert response.status_code == 200
    data = response.json()
    assert data["task_status"] == "failure"
    assert "boom" in data["error_message"]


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


# ---------------------------------------------------------------------------
# POST /api/runs/upload  (multipart upload — stores file, enqueues task)
# ---------------------------------------------------------------------------


@pytest.fixture()
def upload_client(client: TestClient, tmp_path) -> TestClient:
    """Client whose upload directory points at a per-test temp dir."""
    settings = PipelineSettings(upload_dir=str(tmp_path), max_upload_mb=1)
    client.app.dependency_overrides[_pipeline_settings] = lambda: settings
    return client


def test_upload_stores_file_and_enqueues_task(upload_client: TestClient, tmp_path) -> None:
    """A valid PDF upload is written to the upload dir and passed to the task."""
    mock_task = MagicMock()
    mock_task.id = "upload-task-1"

    with patch("docpipe.api.routes.run_pipeline_task") as mock_celery_task:
        mock_celery_task.delay.return_value = mock_task
        response = upload_client.post(
            "/api/runs/upload",
            files={"file": ("report.pdf", b"%PDF-1.4 test", "application/pdf")},
            data={"schema_name": "income_statement"},
        )

    assert response.status_code == 202
    data = response.json()
    assert data["task_id"] == "upload-task-1"
    assert data["filename"] == "report.pdf"
    assert data["size_bytes"] == len(b"%PDF-1.4 test")

    stored_path = mock_celery_task.delay.call_args.args[0]
    assert stored_path.startswith(str(tmp_path.resolve()))
    assert stored_path.endswith("_report.pdf")
    with open(stored_path, "rb") as f:
        assert f.read() == b"%PDF-1.4 test"
    kwargs = mock_celery_task.delay.call_args.kwargs
    assert kwargs["schema_name"] == "income_statement"
    assert kwargs["schema_version"] == "1.0"
    assert kwargs["confidence_threshold"] == 0.75


def test_upload_sanitises_path_traversal(upload_client: TestClient, tmp_path) -> None:
    """Directory components in the client filename are discarded."""
    with patch("docpipe.api.routes.run_pipeline_task") as mock_celery_task:
        mock_celery_task.delay.return_value = MagicMock(id="t")
        response = upload_client.post(
            "/api/runs/upload",
            files={"file": ("../../etc/evil.html", b"<html></html>", "text/html")},
            data={"schema_name": "invoice"},
        )

    assert response.status_code == 202
    assert response.json()["filename"] == "evil.html"
    stored_path = mock_celery_task.delay.call_args.args[0]
    assert os.path.dirname(stored_path) == str(tmp_path.resolve())


def test_upload_rejects_unsupported_type(upload_client: TestClient, tmp_path) -> None:
    """Non-PDF/HTML files return 415 and nothing is enqueued or stored."""
    with patch("docpipe.api.routes.run_pipeline_task") as mock_celery_task:
        response = upload_client.post(
            "/api/runs/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data={"schema_name": "invoice"},
        )

    assert response.status_code == 415
    mock_celery_task.delay.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_upload_rejects_oversized_file(upload_client: TestClient, tmp_path) -> None:
    """Files above max_upload_mb return 413 and the partial file is removed."""
    with patch("docpipe.api.routes.run_pipeline_task") as mock_celery_task:
        response = upload_client.post(
            "/api/runs/upload",
            files={"file": ("big.pdf", b"x" * (1024 * 1024 + 1), "application/pdf")},
            data={"schema_name": "invoice"},
        )

    assert response.status_code == 413
    mock_celery_task.delay.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_upload_rejects_empty_file(upload_client: TestClient, tmp_path) -> None:
    """An empty upload returns 400 and nothing is stored."""
    with patch("docpipe.api.routes.run_pipeline_task") as mock_celery_task:
        response = upload_client.post(
            "/api/runs/upload",
            files={"file": ("empty.pdf", b"", "application/pdf")},
            data={"schema_name": "invoice"},
        )

    assert response.status_code == 400
    mock_celery_task.delay.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_upload_missing_schema_name_returns_422(upload_client: TestClient) -> None:
    """schema_name is a required form field."""
    response = upload_client.post(
        "/api/runs/upload",
        files={"file": ("report.pdf", b"%PDF", "application/pdf")},
    )
    assert response.status_code == 422
