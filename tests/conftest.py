"""Offline test helpers: a fake OpenAI client that returns fixtures.

FakeClient has the same `responses.create` / `responses.parse` interface
as openai.OpenAI. Each call pops the next prepared reply (a Response or
an exception). No network, no API key.
"""

import json
from pathlib import Path

import httpx2
import openai
import pytest
from openai.lib._parsing._responses import parse_response
from openai.types.responses import Response

FIXTURES = Path(__file__).parent / "fixtures"
USAGE = {
    "input_tokens": 420, "output_tokens": 180, "total_tokens": 600,
    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
    "output_tokens_details": {"reasoning_tokens": 64},
}


def fixture_text(name: str) -> str:
    """Raw text of a fixture file."""
    return (FIXTURES / name).read_text(encoding="utf-8")


def fixture_json(name: str) -> dict:
    """A fixture file parsed as JSON."""
    return json.loads(fixture_text(name))


def make_response(output: list, status: str = "completed",
                  reason: str | None = None) -> Response:
    """Build a real openai Response object from output items."""
    response = Response.model_validate({
        "id": "resp_fixture", "created_at": 0, "model": "fixture-model",
        "object": "response", "output": output, "status": status,
        "incomplete_details": {"reason": reason} if reason else None,
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": USAGE,
    })
    response._request_id = "req_fixture"
    return response


def text_response(text: str) -> Response:
    """A completed response whose message is `text`."""
    return make_response([{
        "type": "message", "id": "msg_1", "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text,
                     "annotations": []}],
    }])


def refusal_response(text: str = "I can't help with that.") -> Response:
    """A completed response where the model refused."""
    return make_response([{
        "type": "message", "id": "msg_1", "role": "assistant",
        "status": "completed",
        "content": [{"type": "refusal", "refusal": text}],
    }])


def incomplete_response(reason: str = "max_output_tokens") -> Response:
    """Output stopped early: only reasoning, no message."""
    return make_response(
        [{"type": "reasoning", "id": "rs_1", "summary": []}],
        status="incomplete", reason=reason,
    )


def tool_call_response(arguments: str) -> Response:
    """The model requests save_invoice(arguments)."""
    return make_response([{
        "type": "function_call", "id": "fc_1", "call_id": "call_1",
        "name": "save_invoice", "arguments": arguments,
        "status": "completed",
    }])


def timeout_error() -> openai.APITimeoutError:
    """What the SDK raises after its own retries time out."""
    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    return openai.APITimeoutError(request=request)


def status_error(cls, code: int):
    """An APIStatusError subclass (RateLimitError, BadRequestError...)."""
    request = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx2.Response(code, request=request,
                               headers={"x-request-id": f"req_{code}"})
    return cls(f"Error code: {code}", response=response, body=None)


class FakeResponses:
    """Fake `client.responses`: replays prepared replies in order."""

    def __init__(self, replies: list):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def _next(self, kwargs: dict):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def create(self, **kwargs) -> Response:
        return self._next(kwargs)

    def parse(self, **kwargs):
        # Same parsing code the real SDK runs on a real response.
        return parse_response(text_format=kwargs["text_format"],
                              input_tools=kwargs.get("tools"),
                              response=self._next(kwargs))


class FakeClient:
    """Stands in for openai.OpenAI in tests."""

    def __init__(self, *replies):
        self.responses = FakeResponses(replies)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """No key, no network; out/ and logs/ go to a temp folder."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
