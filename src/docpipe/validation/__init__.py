"""Validation layer — business-rule checks and confidence scoring."""

from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel

from docpipe.models import TransformResult, ValidationReport, Violation
from docpipe.validation.rules import (
    check_balance_sheet,
    check_income_statement,
    check_invoice,
)

__all__ = ["validate"]

# Maps schema_name → rule-checker function.
_RULE_REGISTRY: dict[str, Callable[[BaseModel], list[Violation]]] = {
    "income_statement": check_income_statement,  # type: ignore[assignment]
    "balance_sheet": check_balance_sheet,  # type: ignore[assignment]
    "invoice": check_invoice,  # type: ignore[assignment]
}


def _compute_confidence(model: BaseModel) -> float:
    """Return a 0–1 score based on the fraction of fields populated by the LLM.

    Fields with None or empty-list values count as absent. The currency field
    (always defaulted to 'USD') is excluded so it does not inflate the score.
    """
    data = model.model_dump()
    excluded = {"currency"}
    candidates = {k: v for k, v in data.items() if k not in excluded}
    if not candidates:
        return 0.0
    populated = sum(
        1
        for v in candidates.values()
        if v is not None and v != [] and v != ""
    )
    return round(populated / len(candidates), 4)


def validate(result: TransformResult) -> ValidationReport:
    """Run business-rule checks on a TransformResult and return a ValidationReport.

    Dispatches to the rule checker registered for result.schema_name.
    Unknown schema names produce an empty violations list (no rules defined).
    Confidence is scored from the fraction of non-null fields in the parsed model.
    """
    model: BaseModel = result.parsed_model

    checker = _RULE_REGISTRY.get(result.schema_name)
    violations = checker(model) if checker is not None else []

    confidence = _compute_confidence(model)

    return ValidationReport(
        document_id=result.document_id,
        violations=violations,
        confidence_score=confidence,
    )
