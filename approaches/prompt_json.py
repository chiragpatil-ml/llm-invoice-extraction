"""Approach 1: ask for JSON in the prompt (the naive baseline).

Nothing enforces the format. The model may wrap the JSON in Markdown
fences or add a sentence around it, so we strip and parse defensively.
"""

import json
import logging

from openai import OpenAI

from core.config import SETTINGS
from core.prompts import FIELDS_IN_WORDS, SYSTEM_PROMPT
from core.result import ExtractionResult, FailureKind, validate_invoice

NAME = "prompt_json"
MINIMAL_NAME = "prompt_minimal"
log = logging.getLogger(NAME)


def _build_prompt(text: str) -> str:
    """Describe the JSON in words. Naive: no 'only JSON' rule."""
    return f"Extract this invoice as JSON. {FIELDS_IN_WORDS}\n\n{text}"


def _build_minimal_prompt(text: str) -> str:
    """The first prompt most people write: no field names at all."""
    return f"Extract the invoice data from this text as JSON.\n\n{text}"


def _strip_fences(raw: str) -> str:
    """Keep the part from the first '{' to the last '}'."""
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end < start:
        return raw
    return raw[start:end + 1]


def extract(client: OpenAI, text: str, max_tokens: int) -> ExtractionResult:
    """Ask for JSON in the prompt, then parse and validate it."""
    return _extract(client, _build_prompt(text), max_tokens, NAME)


def extract_minimal(client: OpenAI, text: str,
                    max_tokens: int) -> ExtractionResult:
    """Same, with the minimal prompt (field names left to the model)."""
    prompt = _build_minimal_prompt(text)
    return _extract(client, prompt, max_tokens, MINIMAL_NAME)


def _extract(client: OpenAI, prompt: str, max_tokens: int,
             name: str) -> ExtractionResult:
    """One plain request; the JSON is only asked for, not enforced."""
    result = ExtractionResult(approach=name)
    response = client.responses.create(
        model=SETTINGS.model,
        instructions=SYSTEM_PROMPT,
        input=prompt,
        max_output_tokens=max_tokens,
    )
    result.record(response)
    log.info("raw output starts with: %r", result.raw_text[:30])
    if result.stopped_early(response):
        return result
    try:
        data = json.loads(_strip_fences(result.raw_text))
    except json.JSONDecodeError as exc:
        return result.fail(FailureKind.INVALID_JSON, str(exc))
    return validate_invoice(result, data)
