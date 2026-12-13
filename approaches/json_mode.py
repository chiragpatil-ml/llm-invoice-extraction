"""Approach 2: JSON mode (text.format = json_object).

The API guarantees syntactically valid JSON when the response completes.
It does not enforce our fields or types, so Pydantic can still fail.
"""

import json
import logging

from openai import OpenAI

from core.config import SETTINGS
from core.prompts import FIELDS_IN_WORDS, SYSTEM_PROMPT
from core.result import ExtractionResult, FailureKind, validate_invoice

NAME = "json_mode"
log = logging.getLogger(NAME)


def _build_prompt(text: str) -> str:
    """JSON mode needs the word 'JSON' in the input, or the API errors."""
    return f"Return one JSON object. {FIELDS_IN_WORDS}\n\n{text}"


def extract(client: OpenAI, text: str, max_tokens: int) -> ExtractionResult:
    """JSON mode: valid JSON syntax, then Pydantic checks the shape."""
    result = ExtractionResult(approach=NAME)
    response = client.responses.create(
        model=SETTINGS.model,
        instructions=SYSTEM_PROMPT,
        input=_build_prompt(text),
        text={"format": {"type": "json_object"}},
        max_output_tokens=max_tokens,
    )
    result.record(response)
    if result.stopped_early(response):
        return result
    try:
        data = json.loads(result.raw_text)
    except json.JSONDecodeError as exc:
        return result.fail(FailureKind.INVALID_JSON, str(exc))
    return validate_invoice(result, data)
