"""The Invoice schema: one contract shared by every approach.

Schema only (types, nesting, enums, nullable fields). Business rules such
as "the totals must add up" live in validation/business_rules.py, so a
wrong total is reported as a business problem, not as a parse error.
"""

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (BaseModel, ConfigDict, PlainSerializer,
                      WithJsonSchema)

CENT = Decimal("0.01")


def money_text(value: Decimal) -> str:
    """Money as text with 2 decimals (1156 -> '1156.00'), never rounded."""
    if value == value.quantize(CENT):
        return f"{value:.2f}"
    return str(value)


# Decimal in Python (exact money), a plain JSON number in the schema,
# and "1156.00"-style text when we write JSON files.
Money = Annotated[
    Decimal,
    WithJsonSchema({"type": "number"}),
    PlainSerializer(money_text, return_type=str, when_used="json"),
]


class Currency(StrEnum):
    """Currencies our accounting system accepts."""

    USD = "USD"
    EUR = "EUR"
    GBP = "GBP"
    INR = "INR"


class Vendor(BaseModel):
    """Who sent the invoice."""

    model_config = ConfigDict(extra="forbid")

    name: str
    address: str | None
    tax_id: str | None


class LineItem(BaseModel):
    """One billed line. A discount is a line with a negative amount."""

    model_config = ConfigDict(extra="forbid")

    description: str
    quantity: Money
    unit_price: Money
    amount: Money


class TaxLine(BaseModel):
    """One tax on the invoice, e.g. VAT 19% or sales tax."""

    model_config = ConfigDict(extra="forbid")

    name: str
    rate_percent: Money | None
    amount: Money


class Invoice(BaseModel):
    """Everything we extract from one document."""

    model_config = ConfigDict(extra="forbid")

    document_type: Literal["invoice", "not_invoice"]
    invoice_number: str | None
    issue_date: date | None
    due_date: date | None
    currency: Currency | None
    vendor: Vendor | None
    line_items: list[LineItem]
    subtotal: Money | None
    taxes: list[TaxLine]
    total: Money | None
