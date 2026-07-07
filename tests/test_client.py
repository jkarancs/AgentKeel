"""Client transport behavior: retries, typed errors, SSE parsing, payload shape.

Ported from VidSavant's provider tests (the extraction seed) and extended for
AgentKeel's generalizations: X-Title header, usage accounting, agentkeel hints.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import respx

from agentkeel.client import Client
from agentkeel.errors import (
    AuthError,
    MissingKeyError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
)
from agentkeel.types import Message

BASE = "https://openrouter.ai/api/v1"

CHAT_RESPONSE = {
    "id": "gen-1",
    "model": "test/model",
    "choices": [{"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3},
}


def make_client(api_key: str | None = "sk-or-test", **kwargs) -> Client:
    return Client(api_key, backoff_base_s=0, **kwargs)  # no sleeping between retries


def _messages() -> list[Message]:
    return [Message(role="user", content="hi")]


class TestComplete:
    @respx.mock
    def test_success_captures_text_usage_and_finish_reason(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=CHAT_RESPONSE)
        )
        completion = make_client().complete(_messages(), model="test/model")
        assert completion.text == "Hello!"
        assert completion.model == "test/model"
        assert completion.prompt_tokens == 12
        assert completion.completion_tokens == 3
        assert completion.finish_reason == "stop"
        assert completion.tool_calls == []

        request = route.calls.last.request
        assert request.headers["Authorization"] == "Bearer sk-or-test"
        assert request.headers["X-Title"] == "AgentKeel"
        sent = json.loads(request.content)
        assert sent["model"] == "test/model"
        assert sent["messages"] == [{"role": "user", "content": "hi"}]

    @respx.mock
    def test_usage_accounting_requested_by_default(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=CHAT_RESPONSE)
        )
        make_client().complete(_messages(), model="m")
        assert json.loads(route.calls.last.request.content)["usage"] == {"include": True}

    @respx.mock
    def test_usage_accounting_can_be_disabled(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=CHAT_RESPONSE)
        )
        make_client(request_usage_accounting=False).complete(_messages(), model="m")
        assert "usage" not in json.loads(route.calls.last.request.content)

    @respx.mock
    def test_optional_params_forwarded(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=CHAT_RESPONSE)
        )
        make_client().complete(_messages(), model="m", max_tokens=64, temperature=0.2)
        sent = json.loads(route.calls.last.request.content)
        assert sent["max_tokens"] == 64
        assert sent["temperature"] == 0.2

    @respx.mock
    def test_429_retried_then_succeeds(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            side_effect=[
                httpx.Response(429, json={"error": {"message": "rate limited"}}),
                httpx.Response(200, json=CHAT_RESPONSE),
            ]
        )
        completion = make_client().complete(_messages(), model="m")
        assert completion.text == "Hello!"
        assert route.call_count == 2

    @respx.mock
    def test_429_exhausts_retries(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(429, json={"error": {"message": "rate limited"}})
        )
        with pytest.raises(RateLimitError, match="rate limited"):
            make_client().complete(_messages(), model="m")
        assert route.call_count == 3  # max_attempts

    @respx.mock
    def test_auth_error_is_not_retried(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(401, json={"error": {"message": "bad key"}})
        )
        with pytest.raises(AuthError, match="agentkeel keys set openrouter"):
            make_client().complete(_messages(), model="m")
        assert route.call_count == 1

    @respx.mock
    def test_string_error_shape_surfaced(self) -> None:
        # OpenRouter sometimes sends {"error": "<string>"} rather than a dict
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(400, json={"error": "malformed request"})
        )
        with pytest.raises(ProviderError, match="malformed request"):
            make_client().complete(_messages(), model="m")

    @respx.mock
    def test_timeout_is_typed_and_retried(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            side_effect=httpx.ConnectTimeout("boom")
        )
        with pytest.raises(ProviderTimeoutError, match="timed out"):
            make_client().complete(_messages(), model="m")
        assert route.call_count == 3

    @respx.mock
    def test_5xx_retried(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            side_effect=[
                httpx.Response(502, text="bad gateway"),
                httpx.Response(200, json=CHAT_RESPONSE),
            ]
        )
        assert make_client().complete(_messages(), model="m").text == "Hello!"
        assert route.call_count == 2

    @respx.mock
    def test_non_json_body_is_typed(self) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, text="<html>gateway</html>")
        )
        with pytest.raises(ProviderError, match="non-JSON"):
            make_client().complete(_messages(), model="m")

    @respx.mock
    def test_unexpected_shape_is_typed(self) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json={"choices": []})
        )
        with pytest.raises(ProviderError, match="unexpected response shape"):
            make_client().complete(_messages(), model="m")

    def test_missing_key_raises_actionable_error(self) -> None:
        with pytest.raises(MissingKeyError, match="agentkeel keys set openrouter"):
            make_client(api_key=None).complete(_messages(), model="m")

    def test_missing_key_error_mentions_env_fallback(self) -> None:
        with pytest.raises(MissingKeyError, match="OPENROUTER_API_KEY"):
            make_client(api_key=None).complete(_messages(), model="m")

    @respx.mock
    def test_key_hint_override_lands_in_error_messages(self) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(401, json={"error": {"message": "bad key"}})
        )
        client = make_client(key_hint="vidsavant keys set openrouter")
        with pytest.raises(AuthError, match="vidsavant keys set openrouter"):
            client.complete(_messages(), model="m")
        with pytest.raises(MissingKeyError, match="vidsavant keys set openrouter"):
            make_client(api_key=None, key_hint="vidsavant keys set openrouter").complete(
                _messages(), model="m"
            )


class TestListModels:
    @respx.mock
    def test_parses_and_sorts_catalog(self) -> None:
        respx.get(f"{BASE}/models").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "z/model", "name": "Z", "context_length": 32768},
                        {"id": "a/model", "name": "A", "context_length": 8192},
                    ]
                },
            )
        )
        models = make_client().list_models()
        assert [model.id for model in models] == ["a/model", "z/model"]
        assert models[0].context_length == 8192

    @respx.mock
    def test_works_without_key(self) -> None:
        route = respx.get(f"{BASE}/models").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        assert make_client(api_key=None).list_models() == []
        assert "Authorization" not in route.calls.last.request.headers


class TestStream:
    @respx.mock
    def test_yields_content_deltas_and_skips_sse_comments(self) -> None:
        body = (
            ": OPENROUTER PROCESSING\n\n"
            f"data: {json.dumps({'choices': [{'delta': {'content': 'Hel'}}]})}\n\n"
            f"data: {json.dumps({'choices': [{'delta': {'content': 'lo'}}]})}\n\n"
            "data: [DONE]\n\n"
        )
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(
                200, text=body, headers={"content-type": "text/event-stream"}
            )
        )

        async def consume() -> list[str]:
            return [chunk async for chunk in make_client().stream(_messages(), model="m")]

        assert "".join(asyncio.run(consume())) == "Hello"

    @respx.mock
    def test_unparseable_chunks_are_skipped(self) -> None:
        body = (
            "data: this-is-not-json\n\n"
            f"data: {json.dumps({'choices': [{'delta': {'content': 'ok'}}]})}\n\n"
            "data: [DONE]\n\n"
        )
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(
                200, text=body, headers={"content-type": "text/event-stream"}
            )
        )

        async def consume() -> list[str]:
            return [chunk async for chunk in make_client().stream(_messages(), model="m")]

        assert asyncio.run(consume()) == ["ok"]

    @respx.mock
    def test_stream_error_status_is_typed(self) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(401, json={"error": {"message": "bad key"}})
        )

        async def consume() -> None:
            async for _ in make_client().stream(_messages(), model="m"):
                pass

        with pytest.raises(AuthError):
            asyncio.run(consume())

    def test_missing_key_raises_on_consumption(self) -> None:
        async def consume() -> None:
            async for _ in make_client(api_key=None).stream(_messages(), model="m"):
                pass

        with pytest.raises(MissingKeyError):
            asyncio.run(consume())
