"""Pydantic model and business rules: pure code, no LLM."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from approaches.function_calling import SAVE_INVOICE_TOOL
from models.invoice import Invoice
from tests.conftest import fixture_json
from validation.business_rules import check_business_rules


def test_good_invoices_pass_schema_and_rules():
    for name in ("invoice_1.json", "invoice_2.json"):
        invoice = Invoice.model_validate(fixture_json(name))
        assert check_business_rules(invoice) == []


def test_money_is_exact_decimal():
    invoice = Invoice.model_validate(fixture_json("invoice_1.json"))
    assert invoice.total == Decimal("2857.87")
    assert isinstance(invoice.line_items[0].unit_price, Decimal)


def test_wrong_shape_gives_field_errors():
    with pytest.raises(ValidationError) as info:
        Invoice.model_validate(fixture_json("json_mode_wrong_shape.json"))
    fields = {err["loc"][0] for err in info.value.errors()}
    assert {"invoice_no", "invoice_number", "vendor", "total"} <= fields


def test_bad_totals_are_schema_valid_but_break_rules():
    invoice = Invoice.model_validate(fixture_json("bad_totals.json"))
    issues = check_business_rules(invoice)
    assert [i.rule for i in issues] == ["total"]
    assert "1180.00 + tax 0.00 = 1180.00" in issues[0].message


def test_line_amount_and_subtotal_rules():
    data = fixture_json("invoice_1.json")
    data["line_items"][0]["amount"] = 1000.00
    issues = check_business_rules(Invoice.model_validate(data))
    assert [i.rule for i in issues] == ["line_amount", "subtotal"]


def test_missing_values_are_flagged_not_invented():
    data = fixture_json("invoice_1.json")
    data["invoice_number"] = None
    data["total"] = None
    issues = check_business_rules(Invoice.model_validate(data))
    messages = [i.message for i in issues]
    assert messages == ["missing: invoice_number", "missing: total"]


def test_zero_total_is_rejected_by_rules():
    data = fixture_json("invoice_1.json")
    data["total"] = 0.00
    rules = [i.rule for i in check_business_rules(
        Invoice.model_validate(data))]
    assert rules == ["total", "total"]


def test_strict_schema_follows_structured_outputs_rules():
    schema = SAVE_INVOICE_TOOL["parameters"]
    assert SAVE_INVOICE_TOOL["strict"] is True
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    vendor = schema["$defs"]["Vendor"]
    assert vendor["additionalProperties"] is False
    assert {"type": "null"} in schema["properties"]["total"]["anyOf"]
