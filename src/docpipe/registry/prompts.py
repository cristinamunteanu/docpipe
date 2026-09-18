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
You are a financial document parser. Schema: {schema_name}.

The user will send you a financial document as plain text.
Read it and fill in the JSON template below with values from the document.
Return ONLY the completed JSON object — same keys, same structure, no extra keys, \
no markdown, no explanation.

JSON template (null = not found in document):
{schema_json}

Rules:
- Monetary values must be plain numbers (e.g. 5000000 not "$5,000,000").
- Dates must be ISO-8601 (YYYY-MM-DD) or null.
- Do not invent values. Extract only what the document explicitly states.\
"""

_INVOICE_TEMPLATE = """\
You are a financial document parser. Schema: {schema_name}.

The user will send you an invoice as plain text.
Read it and fill in the JSON template below with values from the document.
Return ONLY the completed JSON object — same keys, same structure, no extra keys, \
no markdown, no explanation.

JSON template (null = not found in document):
{schema_json}

Rules:
- Monetary values must be plain numbers (e.g. 5000000 not "$5,000,000").
- Dates must be ISO-8601 (YYYY-MM-DD) or null.
- Do not invent values. Extract only what the document explicitly states.
- For each line item extract the total amount as stated in the document. \
If the document does not show a line total, compute it as quantity × unit_price.
- payment_status must be exactly one of: "paid", "pending", "overdue". \
Map synonyms: outstanding/unpaid/open → "pending"; \
settled/cleared/complete → "paid"; past due/late → "overdue".\
"""

_BALANCE_SHEET_TEMPLATE = """\
You are a financial document parser. Schema: {schema_name}.

The user will send you a balance sheet as plain text.
Read it and fill in the JSON template below with values from the document.
Return ONLY the completed JSON object — same keys, same structure, no extra keys, \
no markdown, no explanation.

JSON template (null = not found in document):
{schema_json}

Rules:
- Monetary values must be plain numbers (e.g. 5000000 not "$5,000,000").
- Dates must be ISO-8601 (YYYY-MM-DD) or null.
- Do not invent values. Extract only what the document explicitly states.
- If multiple time periods appear side by side, extract values from the most \
recent (leftmost) column only.
- Allowance for doubtful accounts is a contra-asset: subtract it from \
accounts_receivable, do not include it as a separate line.
- For other_current_assets: compute as \
total_current_assets − cash_and_equivalents − accounts_receivable − inventory \
rather than summing individual sub-account lines.\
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
        template=_BALANCE_SHEET_TEMPLATE,
    ),
    ("invoice_extraction", "1.0"): PromptRecord(
        name="invoice_extraction",
        version="1.0",
        template=_INVOICE_TEMPLATE,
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
