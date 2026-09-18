"""Domain Pydantic models for financial document types.

These models are the target shapes that the LLM is asked to populate.
strict=False is intentional: JSON numbers parsed from LLM output may be plain
ints (e.g. 1_000_000) for fields typed as float, which strict mode rejects.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# IncomeStatement
# ---------------------------------------------------------------------------


class IncomeStatement(BaseModel):
    """Structured representation of an income / profit-and-loss statement."""

    model_config = ConfigDict(strict=False)

    company_name: str | None = None
    period_start: str | None = None  # ISO-8601 date, e.g. "2024-01-01"
    period_end: str | None = None    # ISO-8601 date, e.g. "2024-12-31"
    currency: str = "USD"

    revenue: float | None = None
    cost_of_goods_sold: float | None = None
    gross_profit: float | None = None
    operating_expenses: float | None = None
    operating_income: float | None = None
    interest_expense: float | None = None
    income_before_tax: float | None = None
    income_tax_expense: float | None = None
    net_income: float | None = None

    earnings_per_share: float | None = None
    shares_outstanding: float | None = None

    @field_validator("revenue", "cost_of_goods_sold", "income_tax_expense", mode="before")
    @classmethod
    def non_negative(cls, v: float | None) -> float | None:
        """Revenue, COGS, and tax expense must be zero or positive when present."""
        if isinstance(v, (int, float)) and v < 0:
            raise ValueError("value must be >= 0")
        return v

    @field_validator("shares_outstanding", mode="before")
    @classmethod
    def positive_shares(cls, v: float | None) -> float | None:
        """Shares outstanding must be strictly positive when present."""
        if isinstance(v, (int, float)) and v <= 0:
            raise ValueError("shares_outstanding must be > 0")
        return v


# ---------------------------------------------------------------------------
# BalanceSheet
# ---------------------------------------------------------------------------


class BalanceSheet(BaseModel):
    """Structured representation of a balance sheet (statement of financial position)."""

    model_config = ConfigDict(strict=False)

    company_name: str | None = None
    as_of_date: str | None = None  # ISO-8601 date, e.g. "2024-12-31"
    currency: str = "USD"

    # Assets
    cash_and_equivalents: float | None = None
    restricted_cash: float | None = None  # cash restricted from general use
    accounts_receivable: float | None = None
    inventory: float | None = None
    other_current_assets: float | None = None
    total_current_assets: float | None = None
    property_plant_equipment: float | None = None
    intangible_assets: float | None = None
    other_non_current_assets: float | None = None
    total_assets: float | None = None

    # Liabilities
    accounts_payable: float | None = None
    short_term_debt: float | None = None
    other_current_liabilities: float | None = None
    total_current_liabilities: float | None = None
    long_term_debt: float | None = None
    other_non_current_liabilities: float | None = None
    total_liabilities: float | None = None

    # Equity
    common_stock: float | None = None
    retained_earnings: float | None = None
    accumulated_other_comprehensive_income: float | None = None  # AOCI; negative = loss
    other_equity: float | None = None
    total_equity: float | None = None

    @field_validator(
        "cash_and_equivalents",
        "restricted_cash",
        "accounts_receivable",
        "inventory",
        "total_current_assets",
        "total_assets",
        "total_current_liabilities",
        mode="before",
    )
    @classmethod
    def non_negative_balance(cls, v: float | None) -> float | None:
        """Asset and liability totals must be zero or positive when present."""
        if isinstance(v, (int, float)) and v < 0:
            raise ValueError("value must be >= 0")
        return v

    @model_validator(mode="after")
    def derive_other_current_assets(self) -> "BalanceSheet":
        """Compute other_current_assets as total_current_assets residual when absent.

        Derives the value as total_current_assets − cash − AR − inventory so
        that LLM sub-account misclassification errors do not propagate.
        Only runs when other_current_assets is missing but all four inputs are present.
        """
        if (
            self.other_current_assets is None
            and self.total_current_assets is not None
            and self.cash_and_equivalents is not None
            and self.accounts_receivable is not None
            and self.inventory is not None
        ):
            self.other_current_assets = round(
                self.total_current_assets
                - self.cash_and_equivalents
                - self.accounts_receivable
                - self.inventory,
                2,
            )
        return self


# ---------------------------------------------------------------------------
# Invoice
# ---------------------------------------------------------------------------

# Maps LLM payment-status synonyms to the canonical Literal values.
_PAYMENT_STATUS_MAP: dict[str, str] = {
    "paid": "paid", "settled": "paid", "cleared": "paid",
    "complete": "paid", "completed": "paid", "closed": "paid",
    "pending": "pending", "outstanding": "pending", "unpaid": "pending",
    "open": "pending", "issued": "pending", "sent": "pending",
    "overdue": "overdue", "past due": "overdue", "pastdue": "overdue",
    "late": "overdue", "delinquent": "overdue",
}


class InvoiceLineItem(BaseModel):
    """A single line on an invoice."""

    model_config = ConfigDict(strict=False)

    description: str
    quantity: float | None = None
    unit_price: float | None = None
    total: float | None = None

    @model_validator(mode="after")
    def compute_total_if_missing(self) -> "InvoiceLineItem":
        """Derive total from quantity × unit_price when the LLM omits it."""
        if self.total is None and self.quantity is not None and self.unit_price is not None:
            self.total = round(self.quantity * self.unit_price, 2)
        return self


class Invoice(BaseModel):
    """Structured representation of a vendor or customer invoice."""

    model_config = ConfigDict(strict=False)

    invoice_number: str | None = None
    vendor_name: str | None = None
    customer_name: str | None = None
    issue_date: str | None = None  # ISO-8601 date
    due_date: str | None = None    # ISO-8601 date
    currency: str = "USD"

    line_items: list[InvoiceLineItem] = Field(default_factory=list)

    subtotal: float | None = None
    tax_amount: float | None = None
    discount_amount: float | None = None
    total_amount: float | None = None

    payment_status: Literal["paid", "pending", "overdue"] | None = None
    payment_terms: str | None = None

    @field_validator("payment_status", mode="before")
    @classmethod
    def normalise_payment_status(cls, v: object) -> object:
        """Map LLM synonyms to the canonical paid/pending/overdue literals."""
        if isinstance(v, str):
            normalised = _PAYMENT_STATUS_MAP.get(v.lower().strip())
            if normalised is not None:
                return normalised
        return v

    @field_validator("subtotal", "tax_amount", "total_amount", mode="before")
    @classmethod
    def non_negative_amounts(cls, v: float | None) -> float | None:
        """Invoice monetary amounts must be zero or positive when present."""
        if isinstance(v, (int, float)) and v < 0:
            raise ValueError("value must be >= 0")
        return v

    @field_validator("discount_amount", mode="before")
    @classmethod
    def non_negative_discount(cls, v: float | None) -> float | None:
        """Discount must be zero or positive when present."""
        if isinstance(v, (int, float)) and v < 0:
            raise ValueError("discount_amount must be >= 0")
        return v
