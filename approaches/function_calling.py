"""Approach 4: function calling with a strict save_invoice tool.

The model does not save anything. It returns a *request* to call
save_invoice with JSON arguments. Our code validates those arguments and
only then executes the real function.
"""

import json
import logging
from pathlib import Path

import openai
from openai import OpenAI

from core.config import SETTINGS
from core.prompts import SYSTEM_PROMPT
from core.result import ExtractionResult, FailureKind, validate_invoice
from models.invoice import Invoice
from validation.business_rules import check_business_rules

NAME = "function_call"
log = logging.getLogger(NAME)

# Same Invoice model, now as a strict tool schema.
SAVE_INVOICE_TOOL = openai.pydantic_responses_function_tool(
    Invoice,
    name="save_invoice",
    description="Save one extracted invoice to the accounting system.",
)
FORCE_SAVE = {"type": "function", "name": "save_invoice"}


def extract(client: OpenAI, text: str, max_tokens: int) -> ExtractionResult:
    """Force a save_invoice call and validate its arguments."""
    result = ExtractionResult(approach=NAME)
    response = client.responses.create(
        model=SETTINGS.model,
        instructions=SYSTEM_PROMPT,
        input=text,
        tools=[SAVE_INVOICE_TOOL],
        tool_choice=FORCE_SAVE,
        max_output_tokens=max_tokens,
    )
    result.record(response)
    if result.stopped_early(response):
        return result
    call = _find_call(response)
    if call is None:
        return result.fail(FailureKind.INVALID_JSON, "no save_invoice call")
    log.info("call requested: %s (%s)", call.name, call.call_id)
    return _parse_arguments(result, call.arguments)


def _find_call(response):
    """Return the save_invoice function_call item, or None."""
    for item in response.output:
        if item.type == "function_call" and item.name == "save_invoice":
            return item
    return None


def _parse_arguments(result: ExtractionResult, arguments: str):
    """Arguments arrive as a JSON string: parse, then Pydantic."""
    result.raw_text = arguments
    try:
        data = json.loads(arguments)
    except json.JSONDecodeError as exc:
        return result.fail(FailureKind.INVALID_JSON, str(exc))
    return validate_invoice(result, data)


def save_invoice(invoice: Invoice, path: Path) -> Path:
    """The real tool: write the invoice to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(invoice.model_dump_json(indent=2), encoding="utf-8")
    return path


def execute_if_valid(result: ExtractionResult, path: Path) -> bool:
    """Run save_invoice only after schema and business rules pass."""
    if not result.ok:
        log.warning("not executed: %s", result.failure_kind.value)
        return False
    issues = check_business_rules(result.invoice)
    if issues:
        log.warning("not executed: %d business issue(s)", len(issues))
        return False
    save_invoice(result.invoice, path)
    log.info("executed save_invoice -> %s", path.as_posix())
    return True
