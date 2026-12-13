"""Approach 3: Structured Outputs with responses.parse(text_format=...).

The SDK turns the Invoice model into a strict JSON schema and the model's
output is constrained to it. Still check: incomplete output and refusals.
"""

import logging

from openai import OpenAI
from pydantic import ValidationError

from core.config import SETTINGS
from core.prompts import SYSTEM_PROMPT
from core.result import ExtractionResult, FailureKind, short_errors
from models.invoice import Invoice

NAME = "structured"
log = logging.getLogger(NAME)


def extract(client: OpenAI, text: str, max_tokens: int) -> ExtractionResult:
    """Schema-constrained output, parsed straight into an Invoice."""
    result = ExtractionResult(approach=NAME)
    try:
        response = client.responses.parse(
            model=SETTINGS.model,
            instructions=SYSTEM_PROMPT,
            input=text,
            text_format=Invoice,
            max_output_tokens=max_tokens,
        )
    except ValidationError as exc:  # the output was cut off mid-JSON
        return result.fail(FailureKind.SCHEMA, short_errors(exc))
    result.record(response)
    if result.stopped_early(response):
        return result
    if response.output_parsed is None:
        return result.fail(FailureKind.SCHEMA, "no parsed output")
    return result.succeed(response.output_parsed)
