"""Unit tests for src/docpipe/schemas/."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from docpipe.schemas import (
    BalanceSheet,
    IncomeStatement,
    Invoice,
    InvoiceLineItem,
    SchemaNotFoundError,
    get_schema,
    list_schemas,
)

# ---------------------------------------------------------------------------
# IncomeStatement
# ---------------------------------------------------------------------------


def test_income_statement_minimal():
    """IncomeStatement accepts a fully empty payload (all fields optional)."""
    model = IncomeStatement()
    assert model.currency == "USD"
    assert model.revenue is None
    assert model.net_income is None


def test_income_statement_full():
    """IncomeStatement round-trips all populated fields correctly."""
    model = IncomeStatement(
        company_name="Acme Corp",
        period_start="2024-01-01",
        period_end="2024-12-31",
        revenue=1_000_000,
        cost_of_goods_sold=400_000,
        gross_profit=600_000,
        operating_expenses=200_000,
        operating_income=400_000,
        net_income=320_000,
        currency="USD",
    )
    assert model.company_name == "Acme Corp"
    assert model.revenue == 1_000_000
    assert model.gross_profit == 600_000


def test_income_statement_json_int_accepted_as_float():
    """Integer values (as returned in JSON) are accepted for float fields."""
    model = IncomeStatement(revenue=5_000_000)
    assert model.revenue == 5_000_000.0


def test_income_statement_negative_revenue_rejected():
    """Negative revenue raises a ValidationError."""
    with pytest.raises(ValidationError):
        IncomeStatement(revenue=-1)


def test_income_statement_negative_cogs_rejected():
    """Negative cost_of_goods_sold raises a ValidationError."""
    with pytest.raises(ValidationError):
        IncomeStatement(cost_of_goods_sold=-500)


def test_income_statement_zero_shares_rejected():
    """shares_outstanding of 0 raises a ValidationError (must be > 0)."""
    with pytest.raises(ValidationError):
        IncomeStatement(shares_outstanding=0)


def test_income_statement_negative_net_income_allowed():
    """Net income can be negative (a loss is valid)."""
    model = IncomeStatement(net_income=-50_000)
    assert model.net_income == -50_000


def test_income_statement_serializes_to_dict():
    """IncomeStatement serialises to a plain dict via model_dump()."""
    model = IncomeStatement(company_name="XYZ", revenue=100.0)
    data = model.model_dump()
    assert data["company_name"] == "XYZ"
    assert data["revenue"] == 100.0


# ---------------------------------------------------------------------------
# BalanceSheet
# ---------------------------------------------------------------------------


def test_balance_sheet_minimal():
    """BalanceSheet accepts an empty payload."""
    model = BalanceSheet()
    assert model.currency == "USD"
    assert model.total_assets is None


def test_balance_sheet_full():
    """BalanceSheet stores all populated fields correctly."""
    model = BalanceSheet(
        company_name="Acme Corp",
        as_of_date="2024-12-31",
        cash_and_equivalents=500_000,
        accounts_receivable=200_000,
        total_assets=1_500_000,
        total_liabilities=600_000,
        total_equity=900_000,
    )
    assert model.total_assets == 1_500_000
    assert model.total_equity == 900_000


def test_balance_sheet_negative_cash_rejected():
    """Negative cash_and_equivalents raises a ValidationError."""
    with pytest.raises(ValidationError):
        BalanceSheet(cash_and_equivalents=-1)


def test_balance_sheet_negative_total_assets_rejected():
    """Negative total_assets raises a ValidationError."""
    with pytest.raises(ValidationError):
        BalanceSheet(total_assets=-100)


def test_balance_sheet_negative_equity_allowed():
    """Negative equity is valid (insolvent company)."""
    model = BalanceSheet(total_equity=-200_000)
    assert model.total_equity == -200_000


def test_balance_sheet_json_int_accepted():
    """Integer values accepted for float fields (mirrors JSON parsing)."""
    model = BalanceSheet(total_assets=2_000_000)
    assert model.total_assets == 2_000_000.0


# ---------------------------------------------------------------------------
# Invoice
# ---------------------------------------------------------------------------


def test_invoice_minimal():
    """Invoice accepts an empty payload."""
    model = Invoice()
    assert model.currency == "USD"
    assert model.line_items == []
    assert model.payment_status is None


def test_invoice_full():
    """Invoice stores all populated fields including nested line items."""
    model = Invoice(
        invoice_number="INV-2024-001",
        vendor_name="Supplier Ltd",
        customer_name="Buyer Corp",
        issue_date="2024-11-01",
        due_date="2024-11-30",
        line_items=[
            InvoiceLineItem(description="Consulting", quantity=10, unit_price=200.0, total=2000.0),
            InvoiceLineItem(description="Travel expenses", total=350.0),
        ],
        subtotal=2350.0,
        tax_amount=235.0,
        total_amount=2585.0,
        payment_status="pending",
        currency="USD",
    )
    assert model.invoice_number == "INV-2024-001"
    assert len(model.line_items) == 2
    assert model.line_items[0].description == "Consulting"
    assert model.payment_status == "pending"
    assert model.total_amount == 2585.0


def test_invoice_paid_status():
    """payment_status='paid' is accepted."""
    model = Invoice(payment_status="paid")
    assert model.payment_status == "paid"


def test_invoice_overdue_status():
    """payment_status='overdue' is accepted."""
    model = Invoice(payment_status="overdue")
    assert model.payment_status == "overdue"


def test_invoice_invalid_status_rejected():
    """Unknown payment_status values raise a ValidationError."""
    with pytest.raises(ValidationError):
        Invoice(payment_status="refunded")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("unpaid", "pending"), ("Settled", "paid"), (" past due ", "overdue")],
)
def test_invoice_status_synonyms_normalised(raw: str, expected: str):
    """Common LLM synonyms map to the canonical paid/pending/overdue literals."""
    assert Invoice(payment_status=raw).payment_status == expected


def test_invoice_negative_subtotal_rejected():
    """Negative subtotal raises a ValidationError."""
    with pytest.raises(ValidationError):
        Invoice(subtotal=-100.0)


def test_invoice_negative_tax_rejected():
    """Negative tax_amount raises a ValidationError."""
    with pytest.raises(ValidationError):
        Invoice(tax_amount=-10.0)


def test_invoice_negative_discount_rejected():
    """Negative discount_amount raises a ValidationError."""
    with pytest.raises(ValidationError):
        Invoice(discount_amount=-5.0)


def test_invoice_zero_amounts_allowed():
    """Zero monetary amounts are valid."""
    model = Invoice(subtotal=0.0, tax_amount=0.0, total_amount=0.0)
    assert model.subtotal == 0.0


def test_invoice_line_item_partial_fields():
    """InvoiceLineItem works with only description set."""
    item = InvoiceLineItem(description="Miscellaneous")
    assert item.description == "Miscellaneous"
    assert item.quantity is None
    assert item.total is None


# ---------------------------------------------------------------------------
# Schema registry
# ---------------------------------------------------------------------------


def test_get_schema_income_statement():
    """get_schema returns IncomeStatement for 'income_statement'."""
    cls = get_schema("income_statement", "1.0")
    assert cls is IncomeStatement


def test_get_schema_balance_sheet():
    """get_schema returns BalanceSheet for 'balance_sheet'."""
    cls = get_schema("balance_sheet", "1.0")
    assert cls is BalanceSheet


def test_get_schema_invoice():
    """get_schema returns Invoice for 'invoice'."""
    cls = get_schema("invoice", "1.0")
    assert cls is Invoice


def test_get_schema_default_version():
    """get_schema uses '1.0' as the default version."""
    cls = get_schema("invoice")
    assert cls is Invoice


def test_get_schema_unknown_name_raises():
    """get_schema raises SchemaNotFoundError for an unknown schema name."""
    with pytest.raises(SchemaNotFoundError):
        get_schema("profit_loss")


def test_get_schema_unknown_version_raises():
    """get_schema raises SchemaNotFoundError for an unknown version."""
    with pytest.raises(SchemaNotFoundError):
        get_schema("invoice", "9.9")


def test_get_schema_returns_instantiable_class():
    """The class returned by get_schema can be instantiated without arguments."""
    cls = get_schema("income_statement", "1.0")
    instance = cls()
    assert isinstance(instance, IncomeStatement)


def test_list_schemas_contains_all_three():
    """list_schemas includes all three registered schema names."""
    schemas = list_schemas()
    names = {name for name, _ in schemas}
    assert names == {"income_statement", "balance_sheet", "invoice"}


def test_list_schemas_sorted():
    """list_schemas returns results in sorted order."""
    schemas = list_schemas()
    assert schemas == sorted(schemas)


def test_list_schemas_includes_versions():
    """list_schemas includes the version for each schema."""
    schemas = list_schemas()
    assert ("income_statement", "1.0") in schemas
    assert ("balance_sheet", "1.0") in schemas
    assert ("invoice", "1.0") in schemas
