"""The reliability pipeline: classify, retry only what can change, log.

extract_reliably() turns one invoice file into a decision:
ACCEPT (validated JSON written to out/), REVIEW (a person must look),
REJECT (not an invoice / refused) or FAIL (the API call failed).
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime, UTC
from enum import StrEnum
from pathlib import Path
from textwrap import shorten

import openai
from openai import OpenAI

from approaches import APPROACHES
from core.config import FAILURE_LOG, MAX_INPUT_CHARS, OUT_DIR, SETTINGS
from core.result import ExtractionResult, FailureKind
from validation.business_rules import check_business_rules

log = logging.getLogger("pipeline")


class Decision(StrEnum):
    """What happens to a document after extraction."""

    ACCEPT = "ACCEPT"
    REVIEW = "REVIEW"
    REJECT = "REJECT"
    FAIL = "FAIL"


@dataclass
class Outcome:
    """The decision for one document, with the reason."""

    decision: Decision
    reason: str
    result: ExtractionResult


# Which failures are worth one more attempt (the output may change).
RETRY_ONCE = {FailureKind.INVALID_JSON, FailureKind.SCHEMA}

DECISIONS = {
    FailureKind.API: Decision.FAIL,
    FailureKind.INCOMPLETE: Decision.REVIEW,
    FailureKind.REFUSAL: Decision.REJECT,
    FailureKind.INVALID_JSON: Decision.REVIEW,
    FailureKind.SCHEMA: Decision.REVIEW,
    FailureKind.BUSINESS: Decision.REVIEW,
    FailureKind.NOT_INVOICE: Decision.REJECT,
}


def read_invoice(path: Path) -> str:
    """Read an invoice text file, with clear errors for bad input."""
    if not path.is_file():
        raise ValueError(f"file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"file is empty: {path}")
    if len(text) > MAX_INPUT_CHARS:
        raise ValueError(f"file has {len(text)} chars, max {MAX_INPUT_CHARS}")
    return text


def extract_reliably(client: OpenAI, path: Path,
                     approach: str = "structured") -> Outcome:
    """Extract one file with controlled retries, then decide and log."""
    text = read_invoice(path)
    tokens = SETTINGS.max_output_tokens
    for attempt in (1, 2):
        result = run_once(client, approach, text, tokens)
        if attempt == 2 or not should_retry(result):
            break
        log.warning("attempt 1 failed (%s), retrying once",
                    result.failure_kind.value)
        tokens *= 2  # helps when the output was cut off
    outcome = decide(result)
    _finish(path, text, outcome)
    return outcome


def run_once(client: OpenAI, approach: str, text: str,
             max_tokens: int) -> ExtractionResult:
    """One attempt. API errors become a result (the SDK already retried)."""
    try:
        return APPROACHES[approach](client, text, max_tokens)
    except (openai.BadRequestError, openai.AuthenticationError) as exc:
        message = f"{type(exc).__name__} (config bug, not retried): {exc}"
        return _api_failure(approach, exc, message)
    except openai.APIError as exc:
        message = (f"{type(exc).__name__} after "
                   f"{SETTINGS.max_retries} SDK retries: {exc}")
        return _api_failure(approach, exc, message)


def _api_failure(approach: str, exc: openai.APIError,
                 message: str) -> ExtractionResult:
    """Turn an SDK exception into a failed ExtractionResult."""
    result = ExtractionResult(approach=approach)
    result.request_id = getattr(exc, "request_id", None)
    return result.fail(FailureKind.API, message)


def should_retry(result: ExtractionResult) -> bool:
    """Retry only failures where a second attempt can give a new answer."""
    if result.failure_kind in RETRY_ONCE:
        return True
    return (result.failure_kind == FailureKind.INCOMPLETE
            and result.error == "max_output_tokens")


def decide(result: ExtractionResult) -> Outcome:
    """Map a result to ACCEPT / REVIEW / REJECT / FAIL. Writes no files."""
    if result.ok and result.invoice.document_type == "not_invoice":
        result.fail(FailureKind.NOT_INVOICE, "document is not an invoice")
    elif result.ok:
        issues = check_business_rules(result.invoice)
        if issues:
            messages = "; ".join(issue.message for issue in issues)
            result.fail(FailureKind.BUSINESS, messages)
    if result.failure_kind is None:
        return Outcome(Decision.ACCEPT, "all checks passed", result)
    decision = DECISIONS[result.failure_kind]
    if result.error == "content_filter":
        decision = Decision.REJECT
    return Outcome(decision, result.error, result)


def _finish(path: Path, text: str, outcome: Outcome) -> None:
    """ACCEPT -> write out/<name>.json; anything else -> failure log."""
    if outcome.decision == Decision.ACCEPT:
        out = OUT_DIR / f"{path.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(outcome.result.data, indent=2) + "\n",
                       encoding="utf-8")
        log.info("ACCEPT -> %s", out.as_posix())
        return
    log.warning("%s: %s", outcome.decision.value,
                shorten(outcome.reason, 300))
    log_failure(path, text, outcome)


def log_failure(path: Path, text: str, outcome: Outcome) -> None:
    """Append one JSON line per failure. Never the key; text truncated."""
    result = outcome.result
    entry = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "file": path.name,
        "approach": result.approach,
        "decision": outcome.decision.value,
        "kind": result.failure_kind.value,
        "message": result.error[:500],
        "request_id": result.request_id,
        "text_head": text[:200],
    }
    FAILURE_LOG.parent.mkdir(parents=True, exist_ok=True)
    with FAILURE_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
