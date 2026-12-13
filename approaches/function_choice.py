"""Function calling with a real choice: save_invoice OR flag_for_review.

With tool_choice="auto" the model decides which tool to request, or
answers in plain text. The model never executes anything: our code
validates the request and then executes it, or refuses it.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, UTC
from pathlib import Path

import openai
from openai import OpenAI
from pydantic import BaseModel, ConfigDict

from approaches.function_calling import SAVE_INVOICE_TOOL, save_invoice
from core.config import SETTINGS
from core.prompts import SYSTEM_PROMPT
from core.result import ExtractionResult, validate_invoice
from validation.business_rules import check_business_rules

NAME = "function_auto"
REVIEW_QUEUE = Path("logs/review_queue.jsonl")
log = logging.getLogger(NAME)


class ReviewRequest(BaseModel):
    """Arguments of flag_for_review."""

    model_config = ConfigDict(extra="forbid")

    reason: str


FLAG_TOOL = openai.pydantic_responses_function_tool(
    ReviewRequest,
    name="flag_for_review",
    description="Send the document to a person instead of saving it: "
                "use it when it is not an invoice or looks suspicious.",
)


@dataclass
class Action:
    """What the model requested and what our code did with it."""

    tool: str                       # tool name, or "(no tool)"
    arguments: str = ""
    steps: list[str] = field(default_factory=list)
    result: ExtractionResult | None = None


def request_action(client: OpenAI, text: str, max_tokens: int) -> Action:
    """Offer two tools; the model chooses one (or none)."""
    result = ExtractionResult(approach=NAME)
    response = client.responses.create(
        model=SETTINGS.model,
        instructions=SYSTEM_PROMPT,
        input=text,
        tools=[SAVE_INVOICE_TOOL, FLAG_TOOL],
        tool_choice="auto",
        max_output_tokens=max_tokens,
    )
    result.record(response)
    if result.stopped_early(response):
        return Action("(stopped)", steps=[result.error], result=result)
    for item in response.output:
        if item.type == "function_call":
            log.info("call requested: %s", item.name)
            result.raw_text = item.arguments
            return Action(item.name, item.arguments, result=result)
    return Action("(no tool)", result.raw_text, result=result)


def handle(action: Action, out_path: Path) -> Action:
    """requested -> validated -> executed or refused."""
    if action.tool == "save_invoice":
        return _handle_save(action, out_path)
    if action.tool == "flag_for_review":
        return _handle_flag(action)
    action.steps.append("nothing to execute: the model answered in text")
    return action


def _handle_save(action: Action, out_path: Path) -> Action:
    """Validate the invoice arguments; save only if every check passes."""
    try:
        data = json.loads(action.arguments)
    except json.JSONDecodeError as exc:
        action.steps.append(f"refused: arguments are not JSON: {exc}")
        return action
    result = validate_invoice(action.result, data)
    if not result.ok:
        action.steps.append(f"refused: schema error: {result.error}")
        return action
    if result.invoice.document_type == "not_invoice":
        action.steps.append("refused: document_type is not_invoice")
        return action
    issues = check_business_rules(result.invoice)
    if issues:
        reasons = "; ".join(issue.message for issue in issues)
        action.steps.append(f"refused: business rules: {reasons}")
        return action
    save_invoice(result.invoice, out_path)
    action.steps.append(f"executed: save_invoice -> {out_path.as_posix()}")
    return action


def _handle_flag(action: Action) -> Action:
    """Validate the reason; then add the document to the review queue."""
    request = ReviewRequest.model_validate_json(action.arguments)
    if not request.reason.strip():
        action.steps.append("refused: empty reason")
        return action
    REVIEW_QUEUE.parent.mkdir(parents=True, exist_ok=True)
    entry = {"time": datetime.now(UTC).isoformat(timespec="seconds"),
             "reason": request.reason}
    with REVIEW_QUEUE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    action.steps.append(f"executed: added to {REVIEW_QUEUE.as_posix()}")
    return action
