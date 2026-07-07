"""Structured outputs: schema request, validation, one repair attempt, typed failure."""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from pydantic import BaseModel

from agentkeel.client import Client
from agentkeel.errors import StructuredOutputError
from agentkeel.types import Message

BASE = "https://openrouter.ai/api/v1"


class Verdict(BaseModel):
    ok: bool
    score: int
    summary: str


def _chat_response(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "test/model",
            "choices": [
                {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )


VALID = '{"ok": true, "score": 8, "summary": "fine"}'


def make_client() -> Client:
    return Client("sk-or-test", backoff_base_s=0)


def _messages() -> list[Message]:
    return [Message(role="user", content="judge this")]


class TestCompleteStructured:
    @respx.mock
    def test_happy_path_returns_validated_model(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(side_effect=[_chat_response(VALID)])
        verdict = make_client().complete_structured(
            _messages(), model="test/model", output_type=Verdict
        )
        assert verdict == Verdict(ok=True, score=8, summary="fine")

        sent = json.loads(route.calls.last.request.content)
        response_format = sent["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["name"] == "Verdict"
        assert response_format["json_schema"]["strict"] is True
        assert set(response_format["json_schema"]["schema"]["required"]) == {
            "ok",
            "score",
            "summary",
        }

    @respx.mock
    def test_code_fenced_json_is_tolerated(self) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            side_effect=[_chat_response(f"```json\n{VALID}\n```")]
        )
        verdict = make_client().complete_structured(
            _messages(), model="test/model", output_type=Verdict
        )
        assert verdict.score == 8

    @respx.mock
    def test_one_repair_attempt_with_error_fed_back(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            side_effect=[
                _chat_response('{"ok": true, "score": "high"}'),  # wrong type + missing field
                _chat_response(VALID),
            ]
        )
        verdict = make_client().complete_structured(
            _messages(), model="test/model", output_type=Verdict
        )
        assert verdict.ok is True
        assert route.call_count == 2

        repair_request = json.loads(route.calls.last.request.content)
        roles = [message["role"] for message in repair_request["messages"]]
        assert roles == ["user", "assistant", "user"]
        assert repair_request["messages"][1]["content"] == '{"ok": true, "score": "high"}'
        assert "Validation error" in repair_request["messages"][2]["content"]
        assert repair_request["response_format"]["type"] == "json_schema"

    @respx.mock
    def test_second_failure_raises_typed_error(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            side_effect=[
                _chat_response("not json at all"),
                _chat_response('{"still": "wrong"}'),
            ]
        )
        with pytest.raises(StructuredOutputError, match="Verdict") as excinfo:
            make_client().complete_structured(
                _messages(), model="test/model", output_type=Verdict
            )
        assert route.call_count == 2  # exactly one repair attempt, then give up
        assert excinfo.value.raw_text == '{"still": "wrong"}'
        assert excinfo.value.last_error is not None
