"""Unit tests for the Review UI routes (src/docpipe/ui/__init__.py)."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from docpipe.api import create_app
from docpipe.api.routes import _adapter, _engine, _threshold
from docpipe.ui import _engine as ui_engine

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_quarantine_row(
    *,
    error_type: str | None = None,
    confidence_score: float | None = 0.55,
    raw_llm_response: str | None = '{"revenue": 1000000}',
    violations: list | None = None,
) -> dict:
    """Build a minimal quarantine row mapping."""
    return {
        "id": uuid4(),
        "document_id": uuid4(),
        "content_hash": "a" * 64,
        "schema_name": "income_statement",
        "schema_version": "1.0",
        "confidence_score": confidence_score,
        "error_type": error_type,
        "error_message": "something went wrong" if error_type else None,
        "raw_llm_response": raw_llm_response,
        "violations": violations or [],
        "quarantined_at": datetime.now(tz=UTC),
    }


@pytest.fixture()
def mock_engine() -> MagicMock:
    """Mock engine whose connections return an empty quarantine by default."""
    engine = MagicMock()
    conn_ctx = engine.connect.return_value.__enter__.return_value
    conn_ctx.execute.return_value.mappings.return_value.first.return_value = None
    conn_ctx.execute.return_value.mappings.return_value.all.return_value = []
    conn_ctx.execute.return_value.scalar_one.return_value = 0
    return engine


@pytest.fixture()
def txn_engine() -> MagicMock:
    """Mock engine whose begin() context manager simulates a write transaction."""
    engine = MagicMock()
    conn_ctx = engine.begin.return_value.__enter__.return_value
    conn_ctx.execute.return_value.mappings.return_value.first.return_value = None
    conn_ctx.execute.return_value.rowcount = 1
    return engine


@pytest.fixture()
def client(mock_engine: MagicMock) -> TestClient:
    """TestClient with engine overridden for both API and Review UI."""
    app = create_app()
    app.dependency_overrides[_engine] = lambda: mock_engine
    app.dependency_overrides[_adapter] = lambda: MagicMock()
    app.dependency_overrides[_threshold] = lambda: 0.75
    app.dependency_overrides[ui_engine] = lambda: mock_engine
    return TestClient(app, raise_server_exceptions=True)


# ---------------------------------------------------------------------------
# GET /review — list page
# ---------------------------------------------------------------------------


def test_review_list_empty(client: TestClient) -> None:
    """GET /review returns 200 with an empty-state message when no records exist."""
    response = client.get("/review")
    assert response.status_code == 200
    assert "No records in quarantine" in response.text


def test_review_list_shows_record(client: TestClient, mock_engine: MagicMock) -> None:
    """GET /review renders a quarantine row with schema and confidence."""
    row = _make_quarantine_row(confidence_score=0.55)
    conn_ctx = mock_engine.connect.return_value.__enter__.return_value
    conn_ctx.execute.return_value.mappings.return_value.all.return_value = [row]
    conn_ctx.execute.return_value.scalar_one.return_value = 1

    response = client.get("/review")
    assert response.status_code == 200
    assert "income_statement" in response.text
    assert "55%" in response.text


def test_review_list_shows_approve_button_for_extractable(
    client: TestClient, mock_engine: MagicMock
) -> None:
    """Rows with extracted data show the Approve button."""
    row = _make_quarantine_row(raw_llm_response='{"revenue": 5000000}')
    conn_ctx = mock_engine.connect.return_value.__enter__.return_value
    conn_ctx.execute.return_value.mappings.return_value.all.return_value = [row]
    conn_ctx.execute.return_value.scalar_one.return_value = 1

    response = client.get("/review")
    assert "Approve" in response.text


def test_review_list_hides_approve_for_early_failures(
    client: TestClient, mock_engine: MagicMock
) -> None:
    """Rows with error_type (no extracted data) do NOT show the Approve button."""
    row = _make_quarantine_row(
        error_type="corrupt_file",
        raw_llm_response=None,
        confidence_score=None,
    )
    conn_ctx = mock_engine.connect.return_value.__enter__.return_value
    conn_ctx.execute.return_value.mappings.return_value.all.return_value = [row]
    conn_ctx.execute.return_value.scalar_one.return_value = 1

    response = client.get("/review")
    assert "Discard" in response.text
    assert "Approve" not in response.text


def test_review_list_shows_flash_message(client: TestClient) -> None:
    """Flash messages passed as query params are rendered in the page."""
    response = client.get("/review?flash=Record+approved&flash_type=ok")
    assert "Record approved" in response.text


def test_review_list_total_count(client: TestClient, mock_engine: MagicMock) -> None:
    """The page header shows the correct total count of quarantine records."""
    rows = [_make_quarantine_row() for _ in range(3)]
    conn_ctx = mock_engine.connect.return_value.__enter__.return_value
    conn_ctx.execute.return_value.mappings.return_value.all.return_value = rows
    conn_ctx.execute.return_value.scalar_one.return_value = 3

    response = client.get("/review")
    assert "3 records" in response.text


# ---------------------------------------------------------------------------
# POST /review/{id}/approve
# ---------------------------------------------------------------------------


def test_approve_redirects_on_success(mock_engine: MagicMock) -> None:
    """POST /review/{id}/approve redirects to /review with a success flash."""
    row = _make_quarantine_row(raw_llm_response='{"revenue": 5000000}')
    record_id = row["id"]

    # begin() context for the write transaction
    conn_ctx = mock_engine.begin.return_value.__enter__.return_value
    conn_ctx.execute.return_value.mappings.return_value.first.return_value = row

    app = create_app()
    app.dependency_overrides[_engine] = lambda: MagicMock()
    app.dependency_overrides[_adapter] = lambda: MagicMock()
    app.dependency_overrides[_threshold] = lambda: 0.75
    app.dependency_overrides[ui_engine] = lambda: mock_engine

    client = TestClient(app, raise_server_exceptions=True)
    response = client.post(f"/review/{record_id}/approve", follow_redirects=False)

    assert response.status_code == 303
    assert "/review" in response.headers["location"]
    assert "approved" in response.headers["location"]


def test_approve_missing_record_redirects_with_error(mock_engine: MagicMock) -> None:
    """POST /review/{id}/approve with unknown ID redirects with error flash."""
    conn_ctx = mock_engine.begin.return_value.__enter__.return_value
    conn_ctx.execute.return_value.mappings.return_value.first.return_value = None

    app = create_app()
    app.dependency_overrides[_engine] = lambda: MagicMock()
    app.dependency_overrides[_adapter] = lambda: MagicMock()
    app.dependency_overrides[_threshold] = lambda: 0.75
    app.dependency_overrides[ui_engine] = lambda: mock_engine

    client = TestClient(app, raise_server_exceptions=True)
    response = client.post(f"/review/{uuid4()}/approve", follow_redirects=False)

    assert response.status_code == 303
    assert "flash_type=err" in response.headers["location"]


def test_approve_early_failure_row_redirects_with_error(mock_engine: MagicMock) -> None:
    """POST approve on a row with no extracted data redirects with an error flash."""
    row = _make_quarantine_row(
        error_type="corrupt_file",
        raw_llm_response=None,
        confidence_score=None,
    )
    conn_ctx = mock_engine.begin.return_value.__enter__.return_value
    conn_ctx.execute.return_value.mappings.return_value.first.return_value = row

    app = create_app()
    app.dependency_overrides[_engine] = lambda: MagicMock()
    app.dependency_overrides[_adapter] = lambda: MagicMock()
    app.dependency_overrides[_threshold] = lambda: 0.75
    app.dependency_overrides[ui_engine] = lambda: mock_engine

    client = TestClient(app, raise_server_exceptions=True)
    response = client.post(f"/review/{row['id']}/approve", follow_redirects=False)

    assert response.status_code == 303
    assert "flash_type=err" in response.headers["location"]


# ---------------------------------------------------------------------------
# POST /review/{id}/discard
# ---------------------------------------------------------------------------


def test_discard_redirects_on_success(mock_engine: MagicMock) -> None:
    """POST /review/{id}/discard redirects to /review with a success flash."""
    conn_ctx = mock_engine.begin.return_value.__enter__.return_value
    conn_ctx.execute.return_value.rowcount = 1

    app = create_app()
    app.dependency_overrides[_engine] = lambda: MagicMock()
    app.dependency_overrides[_adapter] = lambda: MagicMock()
    app.dependency_overrides[_threshold] = lambda: 0.75
    app.dependency_overrides[ui_engine] = lambda: mock_engine

    client = TestClient(app, raise_server_exceptions=True)
    response = client.post(f"/review/{uuid4()}/discard", follow_redirects=False)

    assert response.status_code == 303
    assert "discarded" in response.headers["location"]


def test_discard_missing_record_redirects_with_error(mock_engine: MagicMock) -> None:
    """POST /review/{id}/discard with unknown ID redirects with error flash."""
    conn_ctx = mock_engine.begin.return_value.__enter__.return_value
    conn_ctx.execute.return_value.rowcount = 0

    app = create_app()
    app.dependency_overrides[_engine] = lambda: MagicMock()
    app.dependency_overrides[_adapter] = lambda: MagicMock()
    app.dependency_overrides[_threshold] = lambda: 0.75
    app.dependency_overrides[ui_engine] = lambda: mock_engine

    client = TestClient(app, raise_server_exceptions=True)
    response = client.post(f"/review/{uuid4()}/discard", follow_redirects=False)

    assert response.status_code == 303
    assert "flash_type=err" in response.headers["location"]
