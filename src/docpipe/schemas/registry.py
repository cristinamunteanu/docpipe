"""Schema registry — maps (schema_name, schema_version) to Pydantic model classes."""

from __future__ import annotations

from pydantic import BaseModel

from docpipe.schemas.financial import BalanceSheet, IncomeStatement, Invoice

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, dict[str, type[BaseModel]]] = {
    "income_statement": {
        "1.0": IncomeStatement,
    },
    "balance_sheet": {
        "1.0": BalanceSheet,
    },
    "invoice": {
        "1.0": Invoice,
    },
}


class SchemaNotFoundError(KeyError):
    """Raised when get_schema() cannot find a (name, version) combination."""


def get_schema(name: str, version: str = "1.0") -> type[BaseModel]:
    """Return the Pydantic model class registered under (name, version).

    Raises SchemaNotFoundError for unknown names or versions.
    """
    versions = _REGISTRY.get(name)
    if versions is None:
        known = ", ".join(sorted(_REGISTRY))
        raise SchemaNotFoundError(
            f"Unknown schema name '{name}'. Known schemas: {known}"
        )
    cls = versions.get(version)
    if cls is None:
        known_versions = ", ".join(sorted(versions))
        raise SchemaNotFoundError(
            f"Unknown version '{version}' for schema '{name}'. "
            f"Known versions: {known_versions}"
        )
    return cls


def list_schemas() -> list[tuple[str, str]]:
    """Return all registered (schema_name, schema_version) pairs, sorted."""
    return sorted(
        (name, version)
        for name, versions in _REGISTRY.items()
        for version in versions
    )
