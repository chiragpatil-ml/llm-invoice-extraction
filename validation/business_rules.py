"""Business rules: checks a JSON schema cannot express.

A schema-valid invoice can still be wrong: line amounts that do not match
quantity x price, a subtotal that is not the sum of the lines, or a total
that is not subtotal + tax. These checks return issues; they never raise.
"""

from dataclasses import dataclass
from decimal import Decimal

from models.invoice import Invoice, money_text

TOLERANCE = Decimal("0.01")


@dataclass(frozen=True)
class Issue:
    """One business problem found in an invoice."""

    rule: str
    message: str


def check_business_rules(invoice: Invoice) -> list[Issue]:
    """Return every business problem in the invoice (empty list = OK)."""
    issues = _line_amounts(invoice)
    issues += _subtotal(invoice)
    issues += _total(invoice)
    issues += _payment_fields(invoice)
    return issues


def _line_amounts(invoice: Invoice) -> list[Issue]:
    """Each line: quantity x unit price must equal the line amount."""
    issues = []
    for n, item in enumerate(invoice.line_items, start=1):
        expected = item.quantity * item.unit_price
        if abs(expected - item.amount) > TOLERANCE:
            issues.append(Issue(
                "line_amount",
                f"line {n}: {item.quantity} x {money_text(item.unit_price)}"
                f" = {expected:.2f}, invoice says {item.amount:.2f}",
            ))
    return issues


def _subtotal(invoice: Invoice) -> list[Issue]:
    """The line amounts must add up to the subtotal."""
    lines_sum = sum((i.amount for i in invoice.line_items), Decimal(0))
    if invoice.subtotal is None:
        return []
    if abs(lines_sum - invoice.subtotal) > TOLERANCE:
        return [Issue(
            "subtotal",
            f"lines sum to {lines_sum:.2f},"
            f" subtotal is {invoice.subtotal:.2f}",
        )]
    return []


def _total(invoice: Invoice) -> list[Issue]:
    """Subtotal (or line sum) + taxes must equal a positive total."""
    if invoice.total is None:
        return []
    base = invoice.subtotal
    if base is None:
        base = sum((i.amount for i in invoice.line_items), Decimal(0))
    tax = sum((t.amount for t in invoice.taxes), Decimal(0))
    issues = []
    if abs(base + tax - invoice.total) > TOLERANCE:
        issues.append(Issue(
            "total",
            f"{base:.2f} + tax {tax:.2f} = {base + tax:.2f},"
            f" total is {invoice.total:.2f}",
        ))
    if invoice.total <= 0:
        issues.append(Issue("total",
                            f"total {invoice.total:.2f} is not > 0"))
    return issues


def _payment_fields(invoice: Invoice) -> list[Issue]:
    """Fields we cannot pay without. Missing means null, never invented."""
    missing = []
    if not invoice.invoice_number:
        missing.append("invoice_number")
    if invoice.vendor is None:
        missing.append("vendor")
    if invoice.currency is None:
        missing.append("currency")
    if invoice.total is None:
        missing.append("total")
    if not invoice.line_items:
        missing.append("line_items")
    return [Issue("required", f"missing: {m}") for m in missing]
