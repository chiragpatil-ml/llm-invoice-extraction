"""Each approach against fixtures: its success and its typical failure.

All model outputs come from tests/fixtures (hand-written in the
documented Responses API shape), never from the network.
"""

import json

from approaches import (function_calling, json_mode, langchain_structured,
                        prompt_json, structured_outputs)
from core.result import FailureKind
from tests.conftest import (FakeClient, fixture_json, fixture_text,
                            incomplete_response, refusal_response,
                            text_response, tool_call_response)

TEXT = "INVOICE BL-7731 ..."


def test_prompt_json_strips_fences_and_prose():
    client = FakeClient(text_response(fixture_text("prompt_fenced.txt")))
    result = prompt_json.extract(client, TEXT, 1000)
    assert result.ok
    assert result.raw_text.startswith("Here is")
    assert result.invoice.invoice_number == "BL-7731"
    assert result.input_tokens == 420 and result.request_id == "req_fixture"


def test_prompt_json_invalid_json_fixture():
    reply = text_response(fixture_text("prompt_invalid_json.txt"))
    result = prompt_json.extract(FakeClient(reply), TEXT, 1000)
    assert result.failure_kind == FailureKind.INVALID_JSON


def test_prompt_json_asks_without_format_enforcement():
    client = FakeClient(text_response(fixture_text("prompt_fenced.txt")))
    prompt_json.extract(client, TEXT, 1000)
    call = client.responses.calls[0]
    assert "text" not in call and "JSON" in call["input"]


def test_json_mode_sends_json_object_format():
    reply = text_response(json.dumps(fixture_json("invoice_2.json")))
    client = FakeClient(reply)
    result = json_mode.extract(client, TEXT, 1000)
    assert result.ok
    call = client.responses.calls[0]
    assert call["text"] == {"format": {"type": "json_object"}}
    assert "JSON" in call["input"]


def test_json_mode_valid_json_wrong_shape_fixture():
    data = fixture_json("json_mode_wrong_shape.json")
    result = json_mode.extract(
        FakeClient(text_response(json.dumps(data))), TEXT, 1000)
    assert result.failure_kind == FailureKind.SCHEMA
    assert result.data == data  # the JSON itself was valid
    assert "invoice_number: missing (no such field)" in result.error


def test_json_mode_incomplete():
    result = json_mode.extract(
        FakeClient(incomplete_response()), TEXT, 1000)
    assert result.failure_kind == FailureKind.INCOMPLETE
    assert result.error == "max_output_tokens"


def test_structured_outputs_returns_typed_invoice():
    reply = text_response(json.dumps(fixture_json("invoice_2.json")))
    client = FakeClient(reply)
    result = structured_outputs.extract(client, TEXT, 1000)
    assert result.ok
    assert str(result.invoice.total) == "4391.1"
    assert client.responses.calls[0]["text_format"].__name__ == "Invoice"


def test_structured_outputs_refusal():
    result = structured_outputs.extract(
        FakeClient(refusal_response()), TEXT, 1000)
    assert result.failure_kind == FailureKind.REFUSAL
    assert result.invoice is None


def test_structured_outputs_cut_off_json_is_schema_error():
    reply = text_response('{"document_type": "invoice", "invoice_')
    result = structured_outputs.extract(FakeClient(reply), TEXT, 1000)
    assert result.failure_kind == FailureKind.SCHEMA


def test_function_call_forces_strict_tool():
    args = json.dumps(fixture_json("invoice_1.json"))
    client = FakeClient(tool_call_response(args))
    result = function_calling.extract(client, TEXT, 1000)
    assert result.ok and result.raw_text == args
    call = client.responses.calls[0]
    assert call["tool_choice"] == {"type": "function",
                                   "name": "save_invoice"}
    assert call["tools"][0]["strict"] is True


def test_function_call_executes_only_after_checks(tmp_path):
    good = function_calling.extract(FakeClient(tool_call_response(
        json.dumps(fixture_json("invoice_1.json")))), TEXT, 1000)
    bad = function_calling.extract(FakeClient(tool_call_response(
        json.dumps(fixture_json("bad_totals.json")))), TEXT, 1000)
    assert function_calling.execute_if_valid(good, tmp_path / "a.json")
    assert not function_calling.execute_if_valid(bad, tmp_path / "b.json")
    assert (tmp_path / "a.json").exists()
    assert not (tmp_path / "b.json").exists()


def test_function_call_missing_call():
    result = function_calling.extract(
        FakeClient(text_response("I saved it.")), TEXT, 1000)
    assert result.failure_kind == FailureKind.INVALID_JSON


class FakeChain:
    """Stands in for ChatOpenAI.with_structured_output(include_raw=True)."""

    def __init__(self, parsed, error=None):
        self.output = {"raw": FakeMessage(), "parsed": parsed,
                       "parsing_error": error}

    def invoke(self, messages):
        return self.output


class FakeMessage:
    usage_metadata = {"input_tokens": 400, "output_tokens": 150}
    response_metadata = {"id": "resp_fixture"}
    tool_calls: list = []
    text = '{"document_type": "invoice"}'


def test_langchain_same_invoice_model(monkeypatch):
    from models.invoice import Invoice
    parsed = Invoice.model_validate(fixture_json("invoice_2.json"))
    monkeypatch.setattr(langchain_structured, "build_chain",
                        lambda max_tokens, method: FakeChain(parsed))
    result = langchain_structured.extract(None, TEXT, 1000)
    assert result.ok and result.output_tokens == 150
    assert result.raw_text.startswith('{"document_type"')
    assert result.request_id == "resp_fixture"


def test_langchain_refusal(monkeypatch):
    from langchain_core.exceptions import ModelRefusalError
    monkeypatch.setattr(
        langchain_structured, "build_chain",
        lambda max_tokens, method: FakeChain(None, ModelRefusalError("no")))
    result = langchain_structured.extract(None, TEXT, 1000)
    assert result.failure_kind == FailureKind.REFUSAL


def test_langchain_chain_uses_strict_json_schema(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-key")
    chain = langchain_structured.build_chain(1000)
    bound = chain.first.steps__["raw"]
    assert bound.bound.use_responses_api is True
    kwargs = bound.kwargs["ls_structured_output_format"]["kwargs"]
    assert kwargs == {"method": "json_schema", "strict": True}
