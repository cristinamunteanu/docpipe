"""Unit tests for src/docpipe/cli.py (pipeline and DB are mocked)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from click.testing import CliRunner

from docpipe.cli import app
from docpipe.models import ErrorType, PipelineOutcome, PipelineStatus

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_outcome(status: PipelineStatus, **kwargs) -> PipelineOutcome:
    """Return a PipelineOutcome for the given status."""
    return PipelineOutcome(document_id=uuid4(), status=status, **kwargs)


@pytest.fixture()
def runner() -> CliRunner:
    """Click test runner that mixes stdout and stderr."""
    return CliRunner()


@pytest.fixture()
def pdf_file(tmp_path: Path) -> Path:
    """A temporary file large enough to pass ingestion's 512-byte minimum."""
    f = tmp_path / "report.pdf"
    f.write_bytes(b"%PDF-1.4 " + b"A" * 600)
    return f


# ---------------------------------------------------------------------------
# docpipe run
# ---------------------------------------------------------------------------


def test_run_stored_exits_zero(runner: CliRunner, pdf_file: Path) -> None:
    """A stored outcome exits with code 0."""
    outcome = _make_outcome(PipelineStatus.STORED, content_hash="a" * 64)

    with (
        patch("docpipe.cli.create_engine"),
        patch("docpipe.cli.build_adapter"),
        patch("docpipe.cli.run_pipeline", return_value=outcome),
    ):
        result = runner.invoke(app, ["run", str(pdf_file), "--schema", "income_statement"])

    assert result.exit_code == 0
    assert "STORED" in result.output


def test_run_failed_exits_one(runner: CliRunner, pdf_file: Path) -> None:
    """A failed outcome exits with code 1."""
    outcome = _make_outcome(
        PipelineStatus.FAILED,
        error_type=ErrorType.CORRUPT_FILE,
        error_message="File too small",
    )

    with (
        patch("docpipe.cli.create_engine"),
        patch("docpipe.cli.build_adapter"),
        patch("docpipe.cli.run_pipeline", return_value=outcome),
    ):
        result = runner.invoke(app, ["run", str(pdf_file), "--schema", "invoice"])

    assert result.exit_code == 1
    assert "FAILED" in result.output
    assert "corrupt_file" in result.output


def test_run_quarantined_exits_zero(runner: CliRunner, pdf_file: Path) -> None:
    """A quarantined outcome exits with code 0 (not a crash — needs human review)."""
    outcome = _make_outcome(PipelineStatus.QUARANTINED, content_hash="b" * 64)

    with (
        patch("docpipe.cli.create_engine"),
        patch("docpipe.cli.build_adapter"),
        patch("docpipe.cli.run_pipeline", return_value=outcome),
    ):
        result = runner.invoke(app, ["run", str(pdf_file), "--schema", "balance_sheet"])

    assert result.exit_code == 0
    assert "QUARANTINED" in result.output


def test_run_duplicate_exits_zero(runner: CliRunner, pdf_file: Path) -> None:
    """A duplicate outcome exits with code 0."""
    outcome = _make_outcome(PipelineStatus.DUPLICATE, content_hash="c" * 64)

    with (
        patch("docpipe.cli.create_engine"),
        patch("docpipe.cli.build_adapter"),
        patch("docpipe.cli.run_pipeline", return_value=outcome),
    ):
        result = runner.invoke(app, ["run", str(pdf_file), "--schema", "invoice"])

    assert result.exit_code == 0
    assert "DUPLICATE" in result.output


def test_run_prints_document_metadata(runner: CliRunner, pdf_file: Path) -> None:
    """The run command prints source path, schema, provider, and threshold."""
    outcome = _make_outcome(PipelineStatus.STORED, content_hash="d" * 64)

    with (
        patch("docpipe.cli.create_engine"),
        patch("docpipe.cli.build_adapter"),
        patch("docpipe.cli.run_pipeline", return_value=outcome),
    ):
        result = runner.invoke(app, ["run", str(pdf_file), "--schema", "invoice"])

    assert str(pdf_file) in result.output
    assert "invoice" in result.output
    assert "Threshold" in result.output


def test_run_quiet_flag_suppresses_metadata(runner: CliRunner, pdf_file: Path) -> None:
    """--quiet prints only the status value, nothing else."""
    outcome = _make_outcome(PipelineStatus.STORED, content_hash="e" * 64)

    with (
        patch("docpipe.cli.create_engine"),
        patch("docpipe.cli.build_adapter"),
        patch("docpipe.cli.run_pipeline", return_value=outcome),
    ):
        result = runner.invoke(app, ["run", str(pdf_file), "--schema", "invoice", "--quiet"])

    assert result.output.strip() == "stored"


def test_run_custom_threshold_forwarded(runner: CliRunner, pdf_file: Path) -> None:
    """--threshold value is forwarded to run_pipeline."""
    outcome = _make_outcome(PipelineStatus.STORED, content_hash="f" * 64)

    with (
        patch("docpipe.cli.create_engine"),
        patch("docpipe.cli.build_adapter"),
        patch("docpipe.cli.run_pipeline", return_value=outcome) as mock_run,
    ):
        runner.invoke(
            app,
            ["run", str(pdf_file), "--schema", "income_statement", "--threshold", "0.9"],
        )

    assert mock_run.call_args.kwargs["confidence_threshold"] == 0.9


def test_run_default_schema_version_is_1_0(runner: CliRunner, pdf_file: Path) -> None:
    """schema_version defaults to '1.0' when --schema-version is not passed."""
    outcome = _make_outcome(PipelineStatus.STORED, content_hash="g" * 64)

    with (
        patch("docpipe.cli.create_engine"),
        patch("docpipe.cli.build_adapter"),
        patch("docpipe.cli.run_pipeline", return_value=outcome) as mock_run,
    ):
        runner.invoke(app, ["run", str(pdf_file), "--schema", "invoice"])

    assert mock_run.call_args.kwargs["schema_version"] == "1.0"


def test_run_missing_schema_option_shows_error(runner: CliRunner, pdf_file: Path) -> None:
    """Omitting --schema prints a usage error and exits non-zero."""
    result = runner.invoke(app, ["run", str(pdf_file)])
    assert result.exit_code != 0
    assert "Missing option" in result.output


def test_run_invalid_schema_choice_shows_error(runner: CliRunner, pdf_file: Path) -> None:
    """An unrecognised schema name prints a usage error."""
    result = runner.invoke(app, ["run", str(pdf_file), "--schema", "profit_loss"])
    assert result.exit_code != 0
    assert "Invalid value" in result.output


def test_run_nonexistent_file_shows_error(runner: CliRunner) -> None:
    """Passing a path that does not exist prints an error and exits non-zero."""
    result = runner.invoke(app, ["run", "/no/such/file.pdf", "--schema", "invoice"])
    assert result.exit_code != 0


def test_run_engine_always_disposed(runner: CliRunner, pdf_file: Path) -> None:
    """Engine is disposed even when run_pipeline raises unexpectedly."""
    mock_engine = MagicMock()

    with (
        patch("docpipe.cli.create_engine", return_value=mock_engine),
        patch("docpipe.cli.build_adapter"),
        patch("docpipe.cli.run_pipeline", side_effect=RuntimeError("oops")),
    ):
        runner.invoke(app, ["run", str(pdf_file), "--schema", "invoice"])

    mock_engine.dispose.assert_called_once()


def test_run_startup_error_exits_nonzero(runner: CliRunner, pdf_file: Path) -> None:
    """If create_engine raises, the command exits with code 1."""
    with patch("docpipe.cli.create_engine", side_effect=Exception("no DB")):
        result = runner.invoke(app, ["run", str(pdf_file), "--schema", "invoice"])

    assert result.exit_code == 1


# ---------------------------------------------------------------------------
# docpipe list-schemas
# ---------------------------------------------------------------------------


def test_list_schemas_prints_all_three(runner: CliRunner) -> None:
    """list-schemas prints income_statement, balance_sheet, and invoice."""
    result = runner.invoke(app, ["list-schemas"])
    assert result.exit_code == 0
    assert "income_statement" in result.output
    assert "balance_sheet" in result.output
    assert "invoice" in result.output


def test_list_schemas_includes_version(runner: CliRunner) -> None:
    """list-schemas includes version numbers."""
    result = runner.invoke(app, ["list-schemas"])
    assert "1.0" in result.output
