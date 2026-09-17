"""Business-rule checkers for each financial schema.

Each public function receives a parsed domain model and returns a list of
Violation objects. An empty list means all rules passed.
"""

from __future__ import annotations

from docpipe.models import Violation
from docpipe.schemas.financial import BalanceSheet, IncomeStatement, Invoice

# Relative tolerance used for floating-point accounting-equation checks.
# Allows for rounding differences in LLM-extracted numbers (e.g. 1%).
_REL_TOLERANCE = 0.01


def _approx_equal(a: float, b: float) -> bool:
    """Return True when |a - b| is within 1% of b, or within $1 absolute."""
    return abs(a - b) <= max(1.0, abs(b) * _REL_TOLERANCE)


def check_income_statement(model: IncomeStatement) -> list[Violation]:
    """Run business-rule checks on an IncomeStatement model."""
    violations: list[Violation] = []

    # Cross-field: gross_profit should equal revenue minus cost_of_goods_sold.
    if all(
        v is not None
        for v in [model.revenue, model.cost_of_goods_sold, model.gross_profit]
    ):
        expected = model.revenue - model.cost_of_goods_sold  # type: ignore[operator]
        if not _approx_equal(model.gross_profit, expected):  # type: ignore[arg-type]
            violations.append(
                Violation(
                    field="gross_profit",
                    rule="gross_profit_equation",
                    message=(
                        f"gross_profit ({model.gross_profit}) does not equal "
                        f"revenue - cost_of_goods_sold ({expected:.2f})"
                    ),
                )
            )

    # Presence: net_income is the headline figure and must be present.
    if model.net_income is None:
        violations.append(
            Violation(
                field="net_income",
                rule="required_field",
                message="net_income is absent — cannot assess profitability",
            )
        )

    # Presence: both period boundary dates must be present together.
    if model.period_start is None or model.period_end is None:
        missing = "period_start" if model.period_start is None else "period_end"
        violations.append(
            Violation(
                field=missing,
                rule="required_field",
                message="period_start and period_end must both be present",
            )
        )

    return violations


def check_balance_sheet(model: BalanceSheet) -> list[Violation]:
    """Run business-rule checks on a BalanceSheet model."""
    violations: list[Violation] = []

    # Accounting equation: total_assets == total_liabilities + total_equity.
    if all(
        v is not None
        for v in [model.total_assets, model.total_liabilities, model.total_equity]
    ):
        expected = model.total_liabilities + model.total_equity  # type: ignore[operator]
        if not _approx_equal(model.total_assets, expected):  # type: ignore[arg-type]
            violations.append(
                Violation(
                    field="total_assets",
                    rule="accounting_equation",
                    message=(
                        f"total_assets ({model.total_assets}) does not equal "
                        f"total_liabilities + total_equity ({expected:.2f})"
                    ),
                )
            )

    # Cross-field: current asset components must sum to total_current_assets.
    if all(
        v is not None
        for v in [
            model.total_current_assets,
            model.cash_and_equivalents,
            model.accounts_receivable,
            model.inventory,
            model.other_current_assets,
        ]
    ):
        subtotal = (
            model.cash_and_equivalents  # type: ignore[operator]
            + model.accounts_receivable
            + model.inventory
            + model.other_current_assets
        )
        if not _approx_equal(subtotal, model.total_current_assets):  # type: ignore[arg-type]
            violations.append(
                Violation(
                    field="other_current_assets",
                    rule="current_assets_equation",
                    message=(
                        f"cash + AR + inventory + other_current ({subtotal:.2f}) "
                        f"does not equal total_current_assets ({model.total_current_assets})"
                    ),
                )
            )

    # Presence: total_assets is the minimum meaningful field.
    if model.total_assets is None:
        violations.append(
            Violation(
                field="total_assets",
                rule="required_field",
                message="total_assets is absent — balance sheet cannot be assessed",
            )
        )

    # Presence: as_of_date must be present.
    if model.as_of_date is None:
        violations.append(
            Violation(
                field="as_of_date",
                rule="required_field",
                message="as_of_date is absent — cannot determine the reporting date",
            )
        )

    return violations


def check_invoice(model: Invoice) -> list[Violation]:
    """Run business-rule checks on an Invoice model."""
    violations: list[Violation] = []

    # Cross-field: total_amount should equal subtotal + tax_amount - discount_amount.
    subtotal = model.subtotal or 0.0
    tax = model.tax_amount or 0.0
    discount = model.discount_amount or 0.0
    if model.total_amount is not None and model.subtotal is not None:
        expected = subtotal + tax - discount
        if not _approx_equal(model.total_amount, expected):
            violations.append(
                Violation(
                    field="total_amount",
                    rule="total_amount_equation",
                    message=(
                        f"total_amount ({model.total_amount}) does not equal "
                        f"subtotal + tax - discount ({expected:.2f})"
                    ),
                )
            )

    # Presence: at least one of vendor_name or invoice_number must be present.
    if model.vendor_name is None and model.invoice_number is None:
        violations.append(
            Violation(
                field="vendor_name",
                rule="required_field",
                message="At least one of vendor_name or invoice_number must be present",
            )
        )

    # Presence: total_amount is required to assess the invoice value.
    if model.total_amount is None:
        violations.append(
            Violation(
                field="total_amount",
                rule="required_field",
                message="total_amount is absent — invoice value cannot be determined",
            )
        )

    return violations
