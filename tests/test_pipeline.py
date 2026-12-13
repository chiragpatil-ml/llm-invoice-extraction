"""Pipeline: retry policy, decisions and the failure log."""

import json
from pathlib import Path

import openai
import pytest

from core import pipeline
from core.pipeline import Decision, extract_reliably
from core.result import FailureKind
from tests.conftest import (FakeClient, fixture_json, fixture_text,
                            incomplete_response, refusal_response,
                            status_error, text_response, timeout_error,
                            tool_call_response)

EXAMPLES = Path(__file__).parents[1] / "examples"
INVOICE_2 = EXAMPLES / "invoice_2.txt"


def good_reply(name: str = "invoice_2.json"):
    return text_response(json.dumps(fixture_json(name)))


def failure_log() -> list[dict]:
    lines = Path("logs/failed_extractions.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_accept_writes_validated_json():
    outcome = extract_reliably(FakeClient(good_reply()), INVOICE_2)
    assert outcome.decision == Decision.ACCEPT
    saved = json.loads(Path("out/invoice_2.json").read_text())
    assert saved["total"] == "4391.10"
    assert not Path("logs").exists()


def test_business_error_goes_to_review_without_retry():
    client = FakeClient(good_reply("bad_totals.json"))
    outcome = extract_reliably(client, INVOICE_2)
    assert outcome.decision == Decision.REVIEW
    assert outcome.result.failure_kind == FailureKind.BUSINESS
    assert len(client.responses.calls) == 1
    assert failure_log()[0]["kind"] == "business_error"


def test_not_invoice_is_rejected():
    client = FakeClient(good_reply("not_invoice.json"))
    outcome = extract_reliably(client, INVOICE_2)
    assert outcome.decision == Decision.REJECT
    assert outcome.result.failure_kind == FailureKind.NOT_INVOICE


def test_incomplete_retries_once_with_more_tokens():
    client = FakeClient(incomplete_response(), good_reply())
    outcome = extract_reliably(client, INVOICE_2)
    assert outcome.decision == Decision.ACCEPT
    first, second = client.responses.calls
    assert second["max_output_tokens"] == 2 * first["max_output_tokens"]


def test_schema_error_retried_once_then_review():
    wrong = fixture_text("json_mode_wrong_shape.json")
    client = FakeClient(text_response(wrong), text_response(wrong))
    outcome = extract_reliably(client, INVOICE_2, approach="json_mode")
    assert outcome.decision == Decision.REVIEW
    assert len(client.responses.calls) == 2


def test_refusal_and_content_filter_are_not_retried():
    client = FakeClient(refusal_response())
    assert extract_reliably(client, INVOICE_2).decision == Decision.REJECT
    client = FakeClient(incomplete_response("content_filter"))
    assert extract_reliably(client, INVOICE_2).decision == Decision.REJECT
    assert len(client.responses.calls) == 1


def test_timeout_is_classified_and_logged():
    client = FakeClient(timeout_error())
    outcome = extract_reliably(client, INVOICE_2)
    assert outcome.decision == Decision.FAIL
    assert outcome.result.failure_kind == FailureKind.API
    entry = failure_log()[0]
    assert entry["kind"] == "api_error"
    assert "APITimeoutError" in entry["message"]
    assert len(entry["text_head"]) <= 200


def test_rate_limit_keeps_request_id():
    client = FakeClient(status_error(openai.RateLimitError, 429))
    outcome = extract_reliably(client, INVOICE_2)
    assert outcome.result.request_id == "req_429"
    assert failure_log()[0]["request_id"] == "req_429"


def test_bad_request_fails_fast():
    client = FakeClient(status_error(openai.BadRequestError, 400))
    outcome = extract_reliably(client, INVOICE_2)
    assert "config bug, not retried" in outcome.reason
    assert len(client.responses.calls) == 1


def test_bad_input_file_has_clear_error(tmp_path):
    empty = tmp_path / "empty.txt"
    empty.write_text("  ")
    with pytest.raises(ValueError, match="file is empty"):
        pipeline.read_invoice(empty)
    with pytest.raises(ValueError, match="file not found"):
        pipeline.read_invoice(tmp_path / "missing.txt")


def test_failure_log_never_contains_the_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-value")
    extract_reliably(FakeClient(timeout_error()), INVOICE_2)
    assert "test-secret-value" not in Path(
        "logs/failed_extractions.jsonl").read_text()


def test_missing_key_gives_clear_message():
    from core.config import make_client
    with pytest.raises(SystemExit, match="OPENAI_API_KEY is missing"):
        make_client()


def test_compare_table_fits_100_columns(monkeypatch, capsys):
    import main
    replies = [good_reply("invoice_1.json"), good_reply("bad_totals.json")]
    replies = [r for _ in range(2) for r in replies]  # prompt + json mode
    replies += [good_reply("invoice_1.json"), refusal_response()]
    replies += [tool_call_response(json.dumps(fixture_json(n)))
                for n in ("invoice_1.json", "not_invoice.json")]
    monkeypatch.setattr(main, "make_client", lambda: FakeClient(*replies))
    monkeypatch.setattr(main, "EXPECTED_FILE", EXAMPLES / "expected.json")
    files = [str(EXAMPLES / "invoice_1.txt"),
             str(EXAMPLES / "broken" / "invoice_bad_totals.txt")]
    main.cmd_compare(type("Args", (), {"files": files, "runs": 1}))
    out = capsys.readouterr().out
    assert "function_call" in out and "REJECT*" in out
    assert max(len(line) for line in out.splitlines()) <= 100
