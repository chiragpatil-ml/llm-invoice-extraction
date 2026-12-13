"""Where each approach breaks: real requests that show the drawbacks.

- cut_off: a small output budget cuts the JSON; json.loads fails.
- json_mode_without_word: JSON mode needs the word "JSON" in the input.
- strict_schema_limit: a schema strict mode does not support -> 400.
"""

import json
import logging

import openai
from openai import OpenAI

from core.config import SETTINGS
from core.prompts import SYSTEM_PROMPT
from core.result import ExtractionResult
from models.invoice import Invoice, Money

log = logging.getLogger("limits")


class InvoiceWithFees(Invoice):
    """Invoice + a free-form fee map: fine in Pydantic, not in strict."""

    fees: dict[str, Money]


def json_error(raw: str) -> str:
    """Try json.loads on a raw output; return the error or 'ok'."""
    try:
        json.loads(raw)
    except json.JSONDecodeError as exc:
        return f"JSONDecodeError: {exc}"
    return "ok"


def cut_off_report(result: ExtractionResult) -> list[str]:
    """Lines that show what a cut-off output looks like."""
    tail = result.raw_text[-60:].replace("\n", " ")
    if not result.raw_text:  # the SDK parse step failed before we saw it
        return [f"status        : {result.failure_kind}",
                f"parse error   : {result.error}"]
    return [
        f"status        : {result.failure_kind or 'completed'}"
        f" ({result.error or 'no error'})",
        f"output tokens : {result.output_tokens}",
        f"output chars  : {len(result.raw_text)}",
        f"last chars    : ...{tail}",
        f"json.loads    : {json_error(result.raw_text)}",
    ]


def json_mode_without_word(client: OpenAI, text: str) -> str:
    """JSON mode with an input that never says 'JSON'."""
    try:
        response = client.responses.create(
            model=SETTINGS.model,
            instructions=SYSTEM_PROMPT,
            input=f"Extract this invoice.\n\n{text}",
            text={"format": {"type": "json_object"}},
            max_output_tokens=SETTINGS.max_output_tokens,
        )
    except openai.BadRequestError as exc:
        return f"{type(exc).__name__}: {exc}"
    return f"no error (status {response.status})"


def strict_schema_limit(client: OpenAI, text: str) -> str:
    """Structured Outputs with a dict field (open-ended keys)."""
    try:
        response = client.responses.parse(
            model=SETTINGS.model,
            instructions=SYSTEM_PROMPT,
            input=text,
            text_format=InvoiceWithFees,
            max_output_tokens=SETTINGS.max_output_tokens,
        )
    except openai.BadRequestError as exc:
        return f"{type(exc).__name__}: {exc}"
    return f"no error (status {response.status})"
