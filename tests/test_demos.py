"""Benefit/drawback demos: shape, consistency, limits, tool choice.

Offline: every model output here is a fixture, never a live response.
"""

import json
import logging
from decimal import Decimal
from pathlib import Path

import openai

import main
from approaches import function_choice, langchain_structured
from core.config import WrappingFormatter
from core.result import ExtractionResult, validate_invoice
from demos import compare, consistency, langchain_view, limits
from demos.shape import shape_of, type_paths
from models.invoice import money_text
from tests.conftest import (FakeClient, fixture_json, make_response,
                            status_error, text_response,
                            tool_call_response)

EXAMPLES = Path(__file__).parents[1] / "examples"
GOOD = json.dumps(fixture_json("invoice_1.json"))


def partial_text_response(text: str):
    """Incomplete response whose message text was cut off."""
    return make_response([{
        "type": "message", "id": "msg_1", "role": "assistant",
        "status": "incomplete",
        "content": [{"type": "output_text", "text": text,
                     "annotations": []}],
    }], status="incomplete", reason="max_output_tokens")


def named_call(name: str, arguments: str):
    """A function_call item for any tool name."""
    return make_response([{
        "type": "function_call", "id": "fc_1", "call_id": "call_1",
        "name": name, "arguments": arguments, "status": "completed",
    }])


def test_shape_finds_wrapper_keys_and_money_types():
    raw = 'Sure:\n{"invoice_no": "A1", "total": "$1,280.00"}'
    shape = shape_of(raw)
    assert shape.parsed and shape.wrapper == "prose"
    assert shape.extra == ("invoice_no",)
    assert "invoice_number" in shape.missing
    assert shape.money_types == "string"
    assert shape_of("```json\n{}\n```").wrapper == "fenced"
    assert not shape_of('{"total": 1,').parsed


def test_schema_shaped_output_matches_and_nulls_are_ignored():
    shape = shape_of(GOOD)
    assert shape.matches_schema and shape.money_types == "number"
    assert type_paths({"a": None, "b": [{"c": 1}]}) == {
        "b:array", "b[].c:number"}


def test_consistency_counts_distinct_shapes(capsys):
    replies = [text_response('{"invoice_date": "2026-11-02"}'),
               text_response('{"date": "2026-11-02"}')]
    runs = consistency.run_many(FakeClient(*replies), "prompt_minimal",
                                "INVOICE", 2, 1000)
    consistency.print_runs(runs)
    out = capsys.readouterr().out
    assert "distinct shapes : 2 in 2 runs" in out
    assert "invoice_date 1" in out and "date 1" in out
    assert "schema ok       : 0/2" in out


def test_cut_off_output_fails_json_loads():
    client = FakeClient(partial_text_response('{"line_items": [{"desc'))
    result = main.run_once(client, "json_mode", "INVOICE", 50)
    lines = limits.cut_off_report(result)
    assert "incomplete (max_output_tokens)" in lines[0]
    assert "JSONDecodeError" in lines[-1]


def test_json_word_and_schema_limit_report_bad_request():
    error = status_error(openai.BadRequestError, 400)
    answer = limits.json_mode_without_word(FakeClient(error), "INVOICE")
    assert answer.startswith("BadRequestError")
    error = status_error(openai.BadRequestError, 400)
    answer = limits.strict_schema_limit(FakeClient(error), "INVOICE")
    assert answer.startswith("BadRequestError")


def test_fee_map_is_an_open_object_in_the_schema():
    fees = limits.InvoiceWithFees.model_json_schema()["properties"]["fees"]
    assert fees["additionalProperties"] == {"type": "number"}


def test_act_offers_two_tools_with_auto_choice():
    client = FakeClient(tool_call_response(GOOD))
    action = function_choice.request_action(client, "INVOICE", 1000)
    call = client.responses.calls[0]
    assert call["tool_choice"] == "auto"
    names = [tool["name"] for tool in call["tools"]]
    assert names == ["save_invoice", "flag_for_review"]
    function_choice.handle(action, Path("out/a.json"))
    assert action.steps == ["executed: save_invoice -> out/a.json"]


def test_act_refuses_bad_totals_and_flags_for_review():
    bad = json.dumps(fixture_json("bad_totals.json"))
    action = function_choice.request_action(
        FakeClient(tool_call_response(bad)), "INVOICE", 1000)
    function_choice.handle(action, Path("out/b.json"))
    assert action.steps[0].startswith("refused: business rules")
    assert not Path("out/b.json").exists()
    flag = named_call("flag_for_review", '{"reason": "meeting notes"}')
    action = function_choice.request_action(FakeClient(flag), "X", 1000)
    function_choice.handle(action, Path("out/c.json"))
    assert "review_queue" in action.steps[0]
    assert Path("logs/review_queue.jsonl").read_text().count("\n") == 1


def test_act_no_tool_and_empty_reason():
    action = function_choice.request_action(
        FakeClient(text_response("This is not an invoice.")), "X", 1000)
    function_choice.handle(action, Path("out/d.json"))
    assert action.tool == "(no tool)"
    assert action.steps[0].startswith("nothing to execute")
    flag = named_call("flag_for_review", '{"reason": "  "}')
    action = function_choice.request_action(FakeClient(flag), "X", 1000)
    function_choice.handle(action, Path("out/e.json"))
    assert action.steps == ["refused: empty reason"]


def test_compare_runs_shows_mixed_decisions_and_stable(capsys,
                                                       monkeypatch):
    bad = json.dumps(fixture_json("bad_totals.json"))
    replies = [text_response(GOOD), text_response(bad)]  # prompt x2
    replies += [text_response(GOOD)] * 4                 # json + struct
    replies += [tool_call_response(GOOD)] * 2            # function call
    monkeypatch.setattr(main, "make_client", lambda: FakeClient(*replies))
    monkeypatch.setattr(main, "EXPECTED_FILE", EXAMPLES / "expected.json")
    args = type("Args", (), {"files": [str(EXAMPLES / "invoice_1.txt")],
                             "runs": 2})
    main.cmd_compare(args)
    out = capsys.readouterr().out
    assert "A/R*" in out and "stable" in out
    assert max(len(line) for line in out.splitlines()) <= 100


def test_decision_cell_agreeing_runs_show_one_word():
    result = ExtractionResult(approach="t")
    outcome = compare.decide(validate_invoice(
        result, fixture_json("invoice_1.json")))
    attempts = [compare.Attempt("a.txt", outcome, shape_of(GOOD))] * 2
    assert compare.decision_cell(attempts, "a.txt", "ACCEPT") == "ACCEPT"
    assert compare.decision_cell(attempts, "a.txt", "REVIEW") == "ACCEPT*"


def test_money_has_two_decimals_and_null_is_clear():
    assert money_text(Decimal("1156")) == "1156.00"
    assert money_text(Decimal("0.125")) == "0.125"
    data = fixture_json("invoice_1.json")
    data["line_items"][0]["unit_price"] = None
    result = validate_invoice(ExtractionResult(approach="t"), data)
    assert "line_items.0.unit_price: missing (null)" in result.error


def test_long_log_lines_wrap_at_word_boundaries():
    formatter = WrappingFormatter("%(levelname)-7s %(name)-13s %(message)s")
    record = logging.LogRecord("result", logging.WARNING, "", 0,
                               "word " * 40, None, None)
    lines = formatter.format(record).splitlines()
    assert len(lines) > 1
    assert all(len(line) <= 96 for line in lines)
    assert all(line.rstrip().endswith("word") for line in lines)


def test_langchain_json_mode_prompt_says_json(monkeypatch):
    messages = langchain_structured._messages("INVOICE", "json_mode")
    assert "JSON" in messages[1][1]
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-key")
    assert "tool_choice" in langchain_view.bound_request("function_calling")
    assert "langchain-core" in langchain_view.extra_packages()
