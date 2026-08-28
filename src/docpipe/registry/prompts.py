"""Prompt registry — versioned extraction prompt templates.

V1 stores templates in-memory. A DB-backed registry (with UI editing and
version history) is a V2 concern.

Each template uses two placeholders:
  {schema_json}    — JSON Schema of the target Pydantic model (injected by transform())
  {schema_name}    — human-readable schema label (injected by transform())
"""

from __future__ import annotations

from typing import NamedTuple


class PromptRecord(NamedTuple):
    """A versioned prompt template returned by get_prompt()."""

    name: str
    version: str
    template: str


class PromptNotFoundError(KeyError):
    """Raised when get_prompt() cannot find a (name, version) combination."""


_BASE_TEMPLATE = """\
You are a financial document parser. Your task is to extract structured data \
from the document provided by the user and return it as a single JSON object.

Target schema ({schema_name}):
{schema_json}

Rules:
- Return ONLY the JSON object — no explanation, no markdown, no code fences.
- Use null for any field the document does not contain.
- All monetary values must be plain numbers (not strings, not formatted with commas).
- All dates must be ISO-8601 format (YYYY-MM-DD) or null.
- Do not invent or estimate values that are not present in the document.\
"""

_PROMPTS: dict[tuple[str, str], PromptRecord] = {
    ("income_statement_extraction", "1.0"): PromptRecord(
        name="income_statement_extraction",
        version="1.0",
        template=_BASE_TEMPLATE,
    ),
    ("balance_sheet_extraction", "1.0"): PromptRecord(
        name="balance_sheet_extraction",
        version="1.0",
        template=_BASE_TEMPLATE,
    ),
    ("invoice_extraction", "1.0"): PromptRecord(
        name="invoice_extraction",
        version="1.0",
        template=_BASE_TEMPLATE,
    ),
}


def get_prompt(name: str, version: str = "1.0") -> PromptRecord:
    """Return the PromptRecord for (name, version).

    Raises PromptNotFoundError for unknown names or versions.
    """
    record = _PROMPTS.get((name, version))
    if record is None:
        known = ", ".join(f"{n}@{v}" for n, v in sorted(_PROMPTS))
        raise PromptNotFoundError(
            f"No prompt '{name}' at version '{version}'. Known: {known}"
        )
    return record


def list_prompts() -> list[tuple[str, str]]:
    """Return all registered (prompt_name, version) pairs, sorted."""
    return sorted(_PROMPTS)
