"""Command-line interface for docpipe — run the pipeline without the API or Celery."""

from __future__ import annotations

import sys

import click
from sqlalchemy import create_engine

from docpipe.config import get_settings
from docpipe.models import PipelineStatus
from docpipe.pipeline import build_adapter, run_pipeline


@click.group()
def app() -> None:
    """docpipe — Unstructured Financial Document ETL Engine."""


@app.command()
@click.argument("source", type=click.Path(exists=True, dir_okay=False, readable=True))
@click.option(
    "--schema",
    "schema_name",
    required=True,
    type=click.Choice(["income_statement", "balance_sheet", "invoice"]),
    help="Target extraction schema.",
)
@click.option(
    "--schema-version",
    default="1.0",
    show_default=True,
    help="Schema version to use.",
)
@click.option(
    "--threshold",
    default=None,
    type=float,
    help="Confidence threshold (default: from settings, usually 0.75).",
)
@click.option("--quiet", is_flag=True, help="Suppress progress output; print only the outcome.")
def run(
    source: str,
    schema_name: str,
    schema_version: str,
    threshold: float | None,
    quiet: bool,
) -> None:
    """Run the full pipeline on SOURCE and print the outcome.

    SOURCE is an absolute or relative path to a PDF, HTML, or DOCX file.
    The pipeline runs synchronously in the foreground — no API or Celery needed.
    """
    settings = get_settings()
    confidence_threshold = (
        threshold if threshold is not None else settings.pipeline.confidence_threshold
    )

    if not quiet:
        click.echo(f"Document  : {source}")
        click.echo(f"Schema    : {schema_name} v{schema_version}")
        click.echo(f"Provider  : {settings.llm.provider} / {settings.llm.model}")
        click.echo(f"Threshold : {confidence_threshold}")
        click.echo("─" * 48)

    try:
        engine = create_engine(
            str(settings.db.url),
            pool_size=2,
            max_overflow=0,
        )
        adapter = build_adapter(settings)
    except Exception as exc:  # noqa: BLE001
        click.secho(f"Startup error: {exc}", fg="red", err=True)
        sys.exit(1)

    try:
        outcome = run_pipeline(
            source,
            schema_name=schema_name,
            schema_version=schema_version,
            engine=engine,
            adapter=adapter,
            confidence_threshold=confidence_threshold,
        )
    finally:
        engine.dispose()

    # Colour-coded status line
    status_colours = {
        PipelineStatus.STORED: "green",
        PipelineStatus.QUARANTINED: "yellow",
        PipelineStatus.DUPLICATE: "cyan",
        PipelineStatus.FAILED: "red",
    }
    colour = status_colours.get(outcome.status, "white")

    if quiet:
        click.echo(outcome.status.value)
    else:
        click.secho(f"Status    : {outcome.status.value.upper()}", fg=colour, bold=True)
        if outcome.content_hash:
            click.echo(f"Hash      : {outcome.content_hash[:16]}…")
        if outcome.error_type:
            click.secho(f"Error     : {outcome.error_type.value}", fg="red")
        if outcome.error_message:
            click.secho(f"Detail    : {outcome.error_message}", fg="red")

    # Exit with non-zero code on failure so scripts can detect it
    if outcome.status == PipelineStatus.FAILED:
        sys.exit(1)


@app.command("list-schemas")
def list_schemas() -> None:
    """Print all registered schema names and versions."""
    from docpipe.schemas.registry import list_schemas as _list

    for name, version in _list():
        click.echo(f"  {name}  (v{version})")
