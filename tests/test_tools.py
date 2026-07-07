"""Tool-call support: parsing, wire round trip, message validation."""

from __future__ import annotations

import json

import httpx
import pytest
import respx
from pydantic import ValidationError

from agentkeel.client import Client
from agentkeel.types import Completion, Message, ToolCall

BASE = "https://openrouter.ai/api/v1"

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

TOOL_CALL_RESPONSE = {
    "id": "gen-2",
    "model": "test/model",
    "choices": [
        {
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Debrecen"}',
                        },
                    }
                ],
            },
            "finish_reason": "tool_calls",
        }
    ],
    "usage": {"prompt_tokens": 40, "completion_tokens": 9},
}


def make_client() -> Client:
    return Client("sk-or-test", backoff_base_s=0)


class TestToolCallParsing:
    @respx.mock
    def test_tool_calls_parsed_from_response(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=TOOL_CALL_RESPONSE)
        )
        completion = make_client().complete(
            [Message(role="user", content="weather in Debrecen?")],
            model="test/model",
            tools=[WEATHER_TOOL],
            tool_choice="auto",
        )
        assert completion.finish_reason == "tool_calls"
        assert completion.text == ""
        [call] = completion.tool_calls
        assert call.id == "call_abc"
        assert call.name == "get_weather"
        assert call.arguments == {"city": "Debrecen"}

        sent = json.loads(route.calls.last.request.content)
        assert sent["tools"] == [WEATHER_TOOL]
        assert sent["tool_choice"] == "auto"

    def test_invalid_arguments_json_kept_raw(self) -> None:
        call = ToolCall.from_wire(
            {"id": "call_1", "function": {"name": "f", "arguments": '{"broken": '}}
        )
        assert call.arguments is None
        assert call.arguments_json == '{"broken": '

    def test_empty_arguments_parse_to_empty_dict(self) -> None:
        call = ToolCall.from_wire({"id": "call_1", "function": {"name": "f"}})
        assert call.arguments == {}

    def test_missing_id_gets_positional_fallback(self) -> None:
        call = ToolCall.from_wire({"function": {"name": "f", "arguments": "{}"}}, index=2)
        assert call.id == "call_2"


class TestToolRoundTrip:
    @respx.mock
    def test_follow_up_request_echoes_calls_and_results(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            side_effect=[
                httpx.Response(200, json=TOOL_CALL_RESPONSE),
                httpx.Response(
                    200,
                    json={
                        "model": "test/model",
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": "Sunny, 31°C."},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                ),
            ]
        )
        client = make_client()
        conversation = [Message(role="user", content="weather in Debrecen?")]
        first = client.complete(conversation, model="test/model", tools=[WEATHER_TOOL])
        [call] = first.tool_calls

        conversation.append(first.as_message())
        conversation.append(Message.tool_result(call.id, '{"temp_c": 31, "sky": "sunny"}'))
        second = client.complete(conversation, model="test/model", tools=[WEATHER_TOOL])
        assert second.text == "Sunny, 31°C."

        sent = json.loads(route.calls.last.request.content)
        assistant_turn, tool_turn = sent["messages"][1], sent["messages"][2]
        assert assistant_turn["role"] == "assistant"
        assert assistant_turn["content"] is None
        assert assistant_turn["tool_calls"] == [
            {
                "id": "call_abc",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Debrecen"}'},
            }
        ]
        assert tool_turn == {
            "role": "tool",
            "content": '{"temp_c": 31, "sky": "sunny"}',
            "tool_call_id": "call_abc",
        }


class TestMessageValidation:
    def test_tool_message_requires_call_id(self) -> None:
        with pytest.raises(ValidationError, match="tool_call_id"):
            Message(role="tool", content="result")

    def test_tool_message_requires_content(self) -> None:
        with pytest.raises(ValidationError, match="content"):
            Message(role="tool", tool_call_id="call_1")

    def test_only_assistant_may_carry_tool_calls(self) -> None:
        call = ToolCall(id="c", name="f", arguments_json="{}", arguments={})
        with pytest.raises(ValidationError, match="assistant"):
            Message(role="user", content="hi", tool_calls=[call])

    def test_content_required_without_tool_calls(self) -> None:
        with pytest.raises(ValidationError, match="content"):
            Message(role="assistant")

    def test_completion_with_text_and_calls_keeps_text_in_message(self) -> None:
        call = ToolCall(id="c", name="f", arguments_json="{}", arguments={})
        completion = Completion(text="thinking aloud", tool_calls=[call])
        message = completion.as_message()
        assert message.content == "thinking aloud"
        assert message.tool_calls == [call]
