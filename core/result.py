"""ExtractionResult: what every approach returns, and FailureKind."""

import logging
import time
from textwrap import shorten
from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import ValidationError

from models.invoice import Invoice

log = logging.getLogger("result")


class FailureKind(StrEnum):
    """Every failure gets exactly one kind; the pipeline acts on it."""

    API = "api_error"
    INCOMPLETE = "incomplete"
    REFUSAL = "refusal"
    INVALID_JSON = "invalid_json"
    SCHEMA = "schema_error"
    BUSINESS = "business_error"
    NOT_INVOICE = "not_invoice"


@dataclass
class ExtractionResult:
    """Output of one extraction attempt, the same for every approach."""

    approach: str
    raw_text: str = ""
    data: dict | None = None
    invoice: Invoice | None = None
    failure_kind: FailureKind | None = None
    error: str = ""
    latency_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    request_id: str | None = None
    started: float = field(default_factory=time.perf_counter, repr=False)

    @property
    def ok(self) -> bool:
        """True when we have a schema-valid Invoice."""
        return self.failure_kind is None and self.invoice is not None

    def fail(self, kind: FailureKind, error: str) -> "ExtractionResult":
        """Mark this result as failed and log why."""
        self.failure_kind, self.error = kind, error
        log.warning("%s: %s", kind.value, shorten(error, 300))
        return self

    def succeed(self, invoice: Invoice) -> "ExtractionResult":
        """Store a schema-valid Invoice."""
        self.invoice = invoice
        self.data = invoice.model_dump(mode="json")
        log.info("schema valid: Invoice %s", invoice.invoice_number)
        return self

    def elapsed_ms(self) -> int:
        """Milliseconds since this attempt started."""
        return int((time.perf_counter() - self.started) * 1000)

    def record(self, response) -> None:
        """Copy latency, tokens, request id and text from an API response."""
        self.latency_ms = self.elapsed_ms()
        if response.usage is not None:
            self.input_tokens = response.usage.input_tokens
            self.output_tokens = response.usage.output_tokens
        self.request_id = getattr(response, "_request_id", None)
        self.raw_text = response.output_text
        log.info("%s: %d ms, %d in / %d out tokens", self.approach,
                 self.latency_ms, self.input_tokens, self.output_tokens)

    def stopped_early(self, response) -> bool:
        """Fail on an incomplete response or a refusal; True if so."""
        if response.status == "incomplete":
            details = response.incomplete_details
            reason = details.reason if details else "unknown"
            self.fail(FailureKind.INCOMPLETE, str(reason))
            return True
        refusal = find_refusal(response)
        if refusal is not None:
            self.fail(FailureKind.REFUSAL, refusal)
            return True
        return False


def find_refusal(response) -> str | None:
    """Return the refusal text if the model refused, else None."""
    for item in response.output:
        if item.type != "message":
            continue
        for part in item.content:
            if part.type == "refusal":
                return part.refusal
    return None


def validate_invoice(result: ExtractionResult, data) -> ExtractionResult:
    """Check parsed JSON against the Invoice model (Pydantic)."""
    result.data = data
    try:
        invoice = Invoice.model_validate(data)
    except ValidationError as exc:
        return result.fail(FailureKind.SCHEMA, short_errors(exc))
    return result.succeed(invoice)


def short_errors(exc: ValidationError, limit: int = 5) -> str:
    """Pydantic errors as short 'field: message' parts."""
    parts = []
    for err in exc.errors()[:limit]:
        where = ".".join(str(p) for p in err["loc"]) or "(root)"
        parts.append(f"{where}: {_plain_message(err)}")
    more = exc.error_count() - limit
    if more > 0:
        parts.append(f"... {more} more")
    count = exc.error_count()
    noun = "error" if count == 1 else "errors"
    return f"{count} {noun} | " + "; ".join(parts)


def _plain_message(err: dict) -> str:
    """Pydantic's message, but clear for the two most common cases."""
    if err["type"] == "missing":
        return "missing (no such field)"
    if err.get("input", "") is None:
        return "missing (null)"
    if err["type"] == "extra_forbidden":
        return "unexpected field"
    return err["msg"]
