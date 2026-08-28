"""Unit tests for src/docpipe/validation/."""

from __future__ import annotations

from uuid import uuid4

from docpipe.models import StopReason, TransformResult
from docpipe.schemas.financial import BalanceSheet, IncomeStatement, Invoice
from docpipe.validation import validate
from docpipe.validation.rules import (
    check_balance_sheet,
    check_income_statement,
    check_invoice,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_transform_result(model: object, schema_name: str) -> TransformResult:
    """Build a minimal TransformResult wrapping the given parsed model."""
    return TransformResult(
        document_id=uuid4(),
        schema_name=schema_name,
        schema_version="1.0",
        prompt_name=f"{schema_name}_extraction",
        prompt_version="1.0",
        parsed_model=model,
        raw_llm_response='{"revenue": 1000}',
        provider="openai",
        model_used="gpt-4o-mini",
        input_tokens=100,
        output_tokens=50,
        stop_reason=StopReason.END_TURN,
        transform_latency_ms=800,
    )


# ---------------------------------------------------------------------------
# IncomeStatement rules
# ---------------------------------------------------------------------------


def test_income_statement_all_rules_pass():
    """A fully populated, internally consistent IncomeStatement has no violations."""
    model = IncomeStatement(
        company_name="Acme",
        period_start="2024-01-01",
        period_end="2024-12-31",
        revenue=1_000_000,
        cost_of_goods_sold=400_000,
        gross_profit=600_000,
        net_income=300_000,
    )
    assert check_income_statement(model) == []


def test_income_statement_missing_net_income():
    """Absent net_income triggers a required_field violation."""
    model = IncomeStatement(
        period_start="2024-01-01",
        period_end="2024-12-31",
        revenue=1_000_000,
    )
    violations = check_income_statement(model)
    fields = {v.field for v in violations}
    assert "net_income" in fields
    assert any(v.rule == "required_field" for v in violations)


def test_income_statement_missing_period_start():
    """Absent period_start triggers a required_field violation."""
    model = IncomeStatement(
        period_end="2024-12-31",
        net_income=100_000,
    )
    violations = check_income_statement(model)
    assert any(v.field == "period_start" for v in violations)


def test_income_statement_missing_period_end():
    """Absent period_end triggers a required_field violation."""
    model = IncomeStatement(
        period_start="2024-01-01",
        net_income=100_000,
    )
    violations = check_income_statement(model)
    assert any(v.field == "period_end" for v in violations)


def test_income_statement_gross_profit_equation_violation():
    """gross_profit != revenue - COGS triggers a gross_profit_equation violation."""
    model = IncomeStatement(
        period_start="2024-01-01",
        period_end="2024-12-31",
        revenue=1_000_000,
        cost_of_goods_sold=400_000,
        gross_profit=700_000,  # should be 600_000
        net_income=300_000,
    )
    violations = check_income_statement(model)
    assert any(v.rule == "gross_profit_equation" for v in violations)


def test_income_statement_gross_profit_within_tolerance():
    """Small rounding differences (within 1%) do not trigger a violation."""
    model = IncomeStatement(
        period_start="2024-01-01",
        period_end="2024-12-31",
        revenue=1_000_000,
        cost_of_goods_sold=400_000,
        gross_profit=599_999,  # off by $1 — within tolerance
        net_income=300_000,
    )
    violations = check_income_statement(model)
    assert not any(v.rule == "gross_profit_equation" for v in violations)


def test_income_statement_partial_fields_skip_equation():
    """Equation check is skipped when any of the three fields is None."""
    model = IncomeStatement(
        period_start="2024-01-01",
        period_end="2024-12-31",
        revenue=1_000_000,
        # cost_of_goods_sold and gross_profit are None
        net_income=300_000,
    )
    violations = check_income_statement(model)
    assert not any(v.rule == "gross_profit_equation" for v in violations)


# ---------------------------------------------------------------------------
# BalanceSheet rules
# ---------------------------------------------------------------------------


def test_balance_sheet_all_rules_pass():
    """A fully populated, balanced BalanceSheet has no violations."""
    model = BalanceSheet(
        as_of_date="2024-12-31",
        total_assets=1_500_000,
        total_liabilities=600_000,
        total_equity=900_000,
    )
    assert check_balance_sheet(model) == []


def test_balance_sheet_accounting_equation_violation():
    """total_assets != liabilities + equity triggers an accounting_equation violation."""
    model = BalanceSheet(
        as_of_date="2024-12-31",
        total_assets=1_500_000,
        total_liabilities=600_000,
        total_equity=800_000,  # should be 900_000
    )
    violations = check_balance_sheet(model)
    assert any(v.rule == "accounting_equation" for v in violations)


def test_balance_sheet_accounting_equation_within_tolerance():
    """Rounding within 1% does not trigger a violation."""
    model = BalanceSheet(
        as_of_date="2024-12-31",
        total_assets=1_000_000,
        total_liabilities=500_000,
        total_equity=499_999,  # off by $1
    )
    violations = check_balance_sheet(model)
    assert not any(v.rule == "accounting_equation" for v in violations)


def test_balance_sheet_missing_total_assets():
    """Absent total_assets triggers a required_field violation."""
    model = BalanceSheet(as_of_date="2024-12-31")
    violations = check_balance_sheet(model)
    assert any(v.field == "total_assets" and v.rule == "required_field" for v in violations)


def test_balance_sheet_missing_as_of_date():
    """Absent as_of_date triggers a required_field violation."""
    model = BalanceSheet(total_assets=1_000_000)
    violations = check_balance_sheet(model)
    assert any(v.field == "as_of_date" for v in violations)


def test_balance_sheet_partial_fields_skip_equation():
    """Equation check is skipped when any of the three total fields is None."""
    model = BalanceSheet(
        as_of_date="2024-12-31",
        total_assets=1_000_000,
        # total_liabilities and total_equity are None
    )
    violations = check_balance_sheet(model)
    assert not any(v.rule == "accounting_equation" for v in violations)


# ---------------------------------------------------------------------------
# Invoice rules
# ---------------------------------------------------------------------------


def test_invoice_all_rules_pass():
    """A fully populated, consistent Invoice has no violations."""
    model = Invoice(
        vendor_name="Supplier Ltd",
        total_amount=2_585.0,
        subtotal=2_350.0,
        tax_amount=235.0,
    )
    assert check_invoice(model) == []


def test_invoice_total_amount_equation_violation():
    """total_amount != subtotal + tax - discount triggers a total_amount_equation violation."""
    model = Invoice(
        vendor_name="Supplier Ltd",
        subtotal=1_000.0,
        tax_amount=100.0,
        total_amount=1_200.0,  # should be 1_100
    )
    violations = check_invoice(model)
    assert any(v.rule == "total_amount_equation" for v in violations)


def test_invoice_total_amount_equation_with_discount():
    """Discount is subtracted correctly in the total equation check."""
    model = Invoice(
        vendor_name="Supplier Ltd",
        subtotal=1_000.0,
        tax_amount=100.0,
        discount_amount=50.0,
        total_amount=1_050.0,  # 1000 + 100 - 50
    )
    assert check_invoice(model) == []


def test_invoice_missing_vendor_and_invoice_number():
    """Absent both vendor_name and invoice_number triggers a required_field violation."""
    model = Invoice(total_amount=500.0)
    violations = check_invoice(model)
    assert any(v.rule == "required_field" and "vendor_name" in v.field for v in violations)


def test_invoice_invoice_number_alone_satisfies_presence():
    """invoice_number alone satisfies the vendor/invoice_number presence rule."""
    model = Invoice(invoice_number="INV-001", total_amount=500.0)
    violations = check_invoice(model)
    assert not any("vendor_name" in v.field for v in violations)


def test_invoice_missing_total_amount():
    """Absent total_amount triggers a required_field violation."""
    model = Invoice(vendor_name="Supplier Ltd")
    violations = check_invoice(model)
    assert any(v.field == "total_amount" and v.rule == "required_field" for v in violations)


def test_invoice_skips_equation_when_subtotal_absent():
    """Equation check is skipped when subtotal is None."""
    model = Invoice(
        vendor_name="Supplier Ltd",
        tax_amount=100.0,
        total_amount=500.0,  # inconsistent but subtotal is None, so no check
    )
    violations = check_invoice(model)
    assert not any(v.rule == "total_amount_equation" for v in violations)


# ---------------------------------------------------------------------------
# validate() dispatch and confidence score
# ---------------------------------------------------------------------------


def test_validate_dispatches_to_income_statement_rules():
    """validate() runs income_statement rules and returns a ValidationReport."""
    model = IncomeStatement(
        period_start="2024-01-01",
        period_end="2024-12-31",
        net_income=300_000,
        revenue=1_000_000,
    )
    result = _make_transform_result(model, "income_statement")
    report = validate(result)

    assert report.document_id == result.document_id
    assert report.passed
    assert report.confidence_score > 0.0


def test_validate_reports_violations():
    """validate() surfaces rule violations in the ValidationReport."""
    model = IncomeStatement()  # all null — many required fields missing
    result = _make_transform_result(model, "income_statement")
    report = validate(result)

    assert not report.passed
    assert len(report.violations) > 0


def test_validate_unknown_schema_name_no_violations():
    """validate() returns an empty violations list for unrecognised schema names."""
    model = IncomeStatement()
    result = _make_transform_result(model, "unknown_schema")
    report = validate(result)

    assert report.violations == []


def test_validate_confidence_full_model():
    """A fully populated model has a high confidence score."""
    model = IncomeStatement(
        company_name="Acme",
        period_start="2024-01-01",
        period_end="2024-12-31",
        revenue=1_000_000,
        cost_of_goods_sold=400_000,
        gross_profit=600_000,
        operating_expenses=200_000,
        operating_income=400_000,
        net_income=300_000,
        earnings_per_share=2.5,
        shares_outstanding=120_000,
        income_tax_expense=100_000,
        interest_expense=50_000,
        income_before_tax=400_000,
    )
    result = _make_transform_result(model, "income_statement")
    report = validate(result)

    assert report.confidence_score > 0.9


def test_validate_confidence_empty_model():
    """An all-null model has a low confidence score."""
    model = IncomeStatement()  # only currency='USD' is populated
    result = _make_transform_result(model, "income_statement")
    report = validate(result)

    assert report.confidence_score < 0.15


def test_validate_passed_false_when_violations_exist():
    """ValidationReport.passed is False when there are any violations."""
    model = IncomeStatement()  # missing net_income, period dates → violations
    result = _make_transform_result(model, "income_statement")
    report = validate(result)

    assert not report.passed
    assert len(report.violations) >= 2


def test_validate_invoice_dispatch():
    """validate() dispatches correctly to invoice rules."""
    model = Invoice(
        vendor_name="Supplier Ltd",
        total_amount=1_000.0,
        subtotal=900.0,
        tax_amount=100.0,
    )
    result = _make_transform_result(model, "invoice")
    report = validate(result)

    assert report.passed
    assert report.confidence_score > 0.0
