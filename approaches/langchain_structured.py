"""Approach 5 (optional): the same Invoice model through LangChain.

with_structured_output(method=...) switches the OpenAI feature with one
argument: "json_schema" (Structured Outputs, default), "function_calling"
or "json_mode". include_raw=True returns the raw message and the parsing
error instead of raising, so we can classify failures and see the raw
output that LangChain would otherwise hide.
"""

import json
import logging

from langchain_core.exceptions import ModelRefusalError
from langchain_openai import ChatOpenAI
from openai import OpenAI

from core.config import SETTINGS
from core.prompts import FIELDS_IN_WORDS, SYSTEM_PROMPT
from core.result import ExtractionResult, FailureKind
from models.invoice import Invoice

NAME = "langchain"
METHODS = ("json_schema", "function_calling", "json_mode")
log = logging.getLogger(NAME)


def build_chain(max_tokens: int, method: str = "json_schema"):
    """ChatOpenAI on the Responses API, bound to the Invoice schema."""
    llm = ChatOpenAI(
        model=SETTINGS.model,
        use_responses_api=True,
        timeout=SETTINGS.timeout_s,
        max_retries=SETTINGS.max_retries,
        max_tokens=max_tokens,
    )
    strict = None if method == "json_mode" else True  # json_mode: no strict
    return llm.with_structured_output(
        Invoice, method=method, strict=strict, include_raw=True
    )


def _messages(text: str, method: str) -> list[tuple[str, str]]:
    """json_mode sends no schema: describe the fields and say 'JSON'."""
    if method == "json_mode":
        text = f"Return one JSON object. {FIELDS_IN_WORDS}\n\n{text}"
    return [("system", SYSTEM_PROMPT), ("human", text)]


def extract(client: OpenAI, text: str, max_tokens: int,
            method: str = "json_schema") -> ExtractionResult:
    """Same Invoice, via LangChain. (client unused: LangChain has its own.)"""
    result = ExtractionResult(approach=f"{NAME}:{method}")
    out = build_chain(max_tokens, method).invoke(_messages(text, method))
    result.latency_ms = result.elapsed_ms()
    _record_raw(result, out["raw"])
    error = out["parsing_error"]
    if isinstance(error, ModelRefusalError):
        return result.fail(FailureKind.REFUSAL, str(error))
    if error is not None or out["parsed"] is None:
        return result.fail(FailureKind.SCHEMA, str(error))
    return result.succeed(out["parsed"])


def _record_raw(result: ExtractionResult, raw) -> None:
    """Tokens, response id and the raw output text or tool arguments."""
    usage = raw.usage_metadata or {}
    result.input_tokens = usage.get("input_tokens", 0)
    result.output_tokens = usage.get("output_tokens", 0)
    result.request_id = raw.response_metadata.get("id")
    calls = getattr(raw, "tool_calls", None) or []
    if calls:
        result.raw_text = json.dumps(calls[0]["args"], indent=2)
    else:
        result.raw_text = str(raw.text)
    log.info("raw: %d ms, %d in / %d out tokens, %s", result.latency_ms,
             result.input_tokens, result.output_tokens,
             "tool call" if calls else "text")
