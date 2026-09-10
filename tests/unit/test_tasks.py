"""Unit tests for src/docpipe/tasks.py (pipeline and DB are mocked)."""

from __future__ import annotations

import contextlib
from unittest.mock import MagicMock, patch
from uuid import uuid4

from docpipe.models import ErrorType, PipelineOutcome, PipelineStatus
from docpipe.tasks import run_pipeline_task


def _make_outcome(status: PipelineStatus, **kwargs) -> PipelineOutcome:
    """Build a PipelineOutcome for the given status."""
    return PipelineOutcome(document_id=uuid4(), status=status, **kwargs)


def test_task_stored_returns_dict():
    """Successful extraction returns a dict with status='stored'."""
    outcome = _make_outcome(PipelineStatus.STORED, content_hash="a" * 64)

    with (
        patch("docpipe.tasks.create_engine"),
        patch("docpipe.tasks.build_adapter"),
        patch("docpipe.tasks.run_pipeline", return_value=outcome),
    ):
        result = run_pipeline_task.run(
            "/tmp/report.pdf",
            schema_name="income_statement",
        )

    assert result["status"] == "stored"
    assert result["content_hash"] == "a" * 64
    assert result["error_type"] is None
    assert result["error_message"] is None


def test_task_quarantined_returns_dict():
    """Low-confidence result returns status='quarantined'."""
    outcome = _make_outcome(PipelineStatus.QUARANTINED, content_hash="b" * 64)

    with (
        patch("docpipe.tasks.create_engine"),
        patch("docpipe.tasks.build_adapter"),
        patch("docpipe.tasks.run_pipeline", return_value=outcome),
    ):
        result = run_pipeline_task.run(
            "/tmp/report.pdf",
            schema_name="balance_sheet",
        )

    assert result["status"] == "quarantined"


def test_task_failed_returns_dict_with_error():
    """Pipeline failure returns status='failed' with error fields populated."""
    outcome = _make_outcome(
        PipelineStatus.FAILED,
        error_type=ErrorType.CORRUPT_FILE,
        error_message="File too small",
    )

    with (
        patch("docpipe.tasks.create_engine"),
        patch("docpipe.tasks.build_adapter"),
        patch("docpipe.tasks.run_pipeline", return_value=outcome),
    ):
        result = run_pipeline_task.run("/tmp/bad.pdf", schema_name="invoice")

    assert result["status"] == "failed"
    assert result["error_type"] == "corrupt_file"
    assert "too small" in result["error_message"]


def test_task_duplicate_returns_dict():
    """Duplicate document returns status='duplicate'."""
    outcome = _make_outcome(PipelineStatus.DUPLICATE, content_hash="c" * 64)

    with (
        patch("docpipe.tasks.create_engine"),
        patch("docpipe.tasks.build_adapter"),
        patch("docpipe.tasks.run_pipeline", return_value=outcome),
    ):
        result = run_pipeline_task.run(
            "/tmp/report.pdf",
            schema_name="income_statement",
        )

    assert result["status"] == "duplicate"


def test_task_disposes_engine_on_success():
    """Engine is always disposed even on success."""
    mock_engine = MagicMock()
    outcome = _make_outcome(PipelineStatus.STORED, content_hash="d" * 64)

    with (
        patch("docpipe.tasks.create_engine", return_value=mock_engine),
        patch("docpipe.tasks.build_adapter"),
        patch("docpipe.tasks.run_pipeline", return_value=outcome),
    ):
        run_pipeline_task.run("/tmp/report.pdf", schema_name="invoice")

    mock_engine.dispose.assert_called_once()


def test_task_disposes_engine_on_failure():
    """Engine is disposed even when run_pipeline raises unexpectedly."""
    mock_engine = MagicMock()

    with (
        patch("docpipe.tasks.create_engine", return_value=mock_engine),
        patch("docpipe.tasks.build_adapter"),
        patch("docpipe.tasks.run_pipeline", side_effect=RuntimeError("boom")),
        contextlib.suppress(RuntimeError),
    ):
        run_pipeline_task.run("/tmp/report.pdf", schema_name="invoice")

    mock_engine.dispose.assert_called_once()


def test_task_passes_schema_version():
    """schema_version kwarg is forwarded to run_pipeline."""
    outcome = _make_outcome(PipelineStatus.STORED, content_hash="e" * 64)

    with (
        patch("docpipe.tasks.create_engine"),
        patch("docpipe.tasks.build_adapter"),
        patch("docpipe.tasks.run_pipeline", return_value=outcome) as mock_run,
    ):
        run_pipeline_task.run(
            "/tmp/report.pdf",
            schema_name="invoice",
            schema_version="2.0",
        )

    assert mock_run.call_args.kwargs["schema_version"] == "2.0"


def test_task_passes_confidence_threshold():
    """confidence_threshold kwarg is forwarded to run_pipeline."""
    outcome = _make_outcome(PipelineStatus.STORED, content_hash="f" * 64)

    with (
        patch("docpipe.tasks.create_engine"),
        patch("docpipe.tasks.build_adapter"),
        patch("docpipe.tasks.run_pipeline", return_value=outcome) as mock_run,
    ):
        run_pipeline_task.run(
            "/tmp/report.pdf",
            schema_name="invoice",
            confidence_threshold=0.9,
        )

    assert mock_run.call_args.kwargs["confidence_threshold"] == 0.9


def test_task_document_id_serialised_as_string():
    """document_id in the returned dict is a plain string (JSON-serialisable)."""
    doc_id = uuid4()
    outcome = PipelineOutcome(
        document_id=doc_id,
        status=PipelineStatus.STORED,
        content_hash="a" * 64,
    )

    with (
        patch("docpipe.tasks.create_engine"),
        patch("docpipe.tasks.build_adapter"),
        patch("docpipe.tasks.run_pipeline", return_value=outcome),
    ):
        result = run_pipeline_task.run("/tmp/report.pdf", schema_name="invoice")

    assert result["document_id"] == str(doc_id)
    assert isinstance(result["document_id"], str)
