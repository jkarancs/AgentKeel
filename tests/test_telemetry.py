"""Telemetry: a row for every call (ok/error/cancelled), cost math, context, aggregation."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import respx
from conftest import FIXTURES, read_calls

from agentkeel.client import Client
from agentkeel.errors import MissingKeyError, RateLimitError
from agentkeel.registry import Registry
from agentkeel.telemetry import SCHEMA_VERSION, Meter
from agentkeel.types import Message

BASE = "https://openrouter.ai/api/v1"

MODELS_PAYLOAD = json.loads((FIXTURES / "models_response.json").read_text(encoding="utf-8"))

PRICED_MODEL = "deepseek/deepseek-v4-flash"  # $0.09/M in, $0.18/M out in the fixture

CHAT_RESPONSE = {
    "model": PRICED_MODEL,
    "choices": [{"message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "cost": 0.00031},
}


def make_client() -> Client:
    Registry().refresh(lambda: MODELS_PAYLOAD)  # prices available for cost computation
    return Client("sk-or-test", backoff_base_s=0)


def _messages() -> list[Message]:
    return [Message(role="user", content="hi")]


class TestCompleteRows:
    @respx.mock
    def test_success_row_with_computed_and_native_cost(self, isolated_home: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=CHAT_RESPONSE)
        )
        make_client().complete(_messages(), model=PRICED_MODEL)
        [row] = read_calls(isolated_home)
        assert row["model"] == PRICED_MODEL
        assert row["kind"] == "complete"
        assert row["status"] == "ok"
        assert row["prompt_tokens"] == 1000
        assert row["completion_tokens"] == 500
        assert row["cost_usd"] == pytest.approx(0.00018)  # 1000*0.09/M + 500*0.18/M
        assert row["provider_cost_usd"] == pytest.approx(0.00031)
        assert row["latency_ms"] >= 0
        assert row["ttft_ms"] is None
        assert row["error"] is None

    @respx.mock
    def test_unknown_model_records_null_cost(self, isolated_home: Path) -> None:
        response = dict(CHAT_RESPONSE, model="unknown/model", usage={"prompt_tokens": 5})
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=response)
        )
        make_client().complete(_messages(), model="unknown/model")
        [row] = read_calls(isolated_home)
        assert row["cost_usd"] is None
        assert row["provider_cost_usd"] is None

    @respx.mock
    def test_failure_lands_a_row_too(self, isolated_home: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(429, json={"error": {"message": "rate limited"}})
        )
        with pytest.raises(RateLimitError):
            make_client().complete(_messages(), model=PRICED_MODEL)
        [row] = read_calls(isolated_home)
        assert row["status"] == "error"
        assert "RateLimitError" in row["error"]
        assert row["cost_usd"] is None

    def test_missing_key_failure_lands_a_row(self, isolated_home: Path) -> None:
        client = Client(api_key=None, backoff_base_s=0)
        with pytest.raises(MissingKeyError):
            client.complete(_messages(), model="m")
        [row] = read_calls(isolated_home)
        assert row["status"] == "error"
        assert "MissingKeyError" in row["error"]


class TestStreamRows:
    @staticmethod
    def _stream_body() -> str:
        final_usage = {"prompt_tokens": 1000, "completion_tokens": 500, "cost": 0.00031}
        chunks = [
            {"model": PRICED_MODEL, "choices": [{"delta": {"content": "He"}}]},
            {"choices": [{"delta": {"content": "y"}}]},
            {"choices": [{"delta": {}}], "usage": final_usage},
        ]
        events = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        return f": OPENROUTER PROCESSING\n\n{events}data: [DONE]\n\n"

    @respx.mock
    def test_stream_row_has_ttft_and_final_usage(self, isolated_home: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(
                200, text=self._stream_body(), headers={"content-type": "text/event-stream"}
            )
        )
        client = make_client()

        async def consume() -> str:
            return "".join([c async for c in client.stream(_messages(), model=PRICED_MODEL)])

        assert asyncio.run(consume()) == "Hey"
        [row] = read_calls(isolated_home)
        assert row["kind"] == "stream"
        assert row["status"] == "ok"
        assert row["ttft_ms"] is not None
        assert row["ttft_ms"] <= row["latency_ms"]
        assert row["prompt_tokens"] == 1000
        assert row["cost_usd"] == pytest.approx(0.00018)
        assert row["provider_cost_usd"] == pytest.approx(0.00031)

    @respx.mock
    def test_abandoned_stream_recorded_as_cancelled(self, isolated_home: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(
                200, text=self._stream_body(), headers={"content-type": "text/event-stream"}
            )
        )
        client = make_client()

        async def take_one() -> str:
            stream = client.stream(_messages(), model=PRICED_MODEL)
            first = await stream.__anext__()
            await stream.aclose()
            return first

        assert asyncio.run(take_one()) == "He"
        [row] = read_calls(isolated_home)
        assert row["kind"] == "stream"
        assert row["status"] == "cancelled"

    @respx.mock
    def test_stream_error_recorded(self, isolated_home: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(401, json={"error": {"message": "bad key"}})
        )
        client = make_client()

        async def consume() -> None:
            async for _ in client.stream(_messages(), model=PRICED_MODEL):
                pass

        with pytest.raises(Exception, match="rejected the API key"):
            asyncio.run(consume())
        [row] = read_calls(isolated_home)
        assert row["status"] == "error"
        assert "rejected the API key" in row["error"]


class TestContext:
    @respx.mock
    def test_context_attributes_calls(self, isolated_home: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=CHAT_RESPONSE)
        )
        client = make_client()
        with client.meter.context(run_id="run-1", agent="vidsavant", task="summarize"):
            client.complete(_messages(), model=PRICED_MODEL)
        client.complete(_messages(), model=PRICED_MODEL)  # outside any context

        attributed, bare = read_calls(isolated_home)
        assert (attributed["run_id"], attributed["agent"], attributed["task"]) == (
            "run-1",
            "vidsavant",
            "summarize",
        )
        assert (bare["run_id"], bare["agent"], bare["task"]) == (None, None, None)

    @respx.mock
    def test_nested_context_merges(self, isolated_home: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=CHAT_RESPONSE)
        )
        client = make_client()
        with client.meter.context(agent="vidsavant"):
            with client.meter.context(task="chat"):
                client.complete(_messages(), model=PRICED_MODEL)
        [row] = read_calls(isolated_home)
        assert row["agent"] == "vidsavant"
        assert row["task"] == "chat"


class TestSchemaAndAggregation:
    def test_schema_version_stamped(self, isolated_home: Path) -> None:
        Meter()
        with sqlite3.connect(isolated_home / "telemetry.db") as conn:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION

    def test_reopening_does_not_remigrate(self) -> None:
        Meter()
        Meter()  # second init over the same file must be a no-op

    @staticmethod
    def _seed(meter: Meter) -> None:
        with meter.context(agent="vidsavant", task="summarize"):
            meter.record(model="a/one", kind="complete", status="ok", latency_ms=10,
                         prompt_tokens=100, completion_tokens=50, cost_usd=0.002)
        with meter.context(agent="keel", task="chat"):
            meter.record(model="b/two", kind="complete", status="ok", latency_ms=10,
                         prompt_tokens=200, completion_tokens=10, cost_usd=0.001)
            meter.record(model="a/one", kind="stream", status="error", latency_ms=10,
                         error="boom")

    def test_aggregate_total_and_grouped(self) -> None:
        meter = Meter()
        self._seed(meter)

        [total] = meter.aggregate()
        assert total["calls"] == 3
        assert total["cost_usd"] == pytest.approx(0.003)
        assert total["prompt_tokens"] == 300

        by_model = {row["key"]: row for row in meter.aggregate(by="model")}
        assert by_model["a/one"]["calls"] == 2
        assert by_model["a/one"]["cost_usd"] == pytest.approx(0.002)
        by_agent = {row["key"]: row for row in meter.aggregate(by="agent")}
        assert by_agent["vidsavant"]["cost_usd"] == pytest.approx(0.002)

    def test_aggregate_since_filters(self) -> None:
        meter = Meter()
        self._seed(meter)
        with meter._connect() as conn:  # age one row far into the past
            conn.execute(
                "UPDATE calls SET ts = ? WHERE model = 'b/two'",
                ((datetime.now(UTC) - timedelta(days=30)).isoformat(),),
            )
        [recent] = meter.aggregate(since=datetime.now(UTC) - timedelta(days=7))
        assert recent["calls"] == 2

    def test_aggregate_rejects_unknown_group(self) -> None:
        with pytest.raises(ValueError, match="group by"):
            Meter().aggregate(by="user; DROP TABLE calls")

    def test_error_messages_truncated(self, isolated_home: Path) -> None:
        Meter().record(model="m", kind="complete", status="error",
                       latency_ms=1, error="x" * 2000)
        [row] = read_calls(isolated_home)
        assert len(row["error"]) == 500


class TestCacheTokens:
    """P8 prompt caching: cache-read/write usage lands on the completion and in the DB."""

    @respx.mock
    def test_openai_details_shape(self, isolated_home: Path) -> None:
        response = dict(
            CHAT_RESPONSE,
            usage={
                "prompt_tokens": 1000,
                "completion_tokens": 500,
                "prompt_tokens_details": {"cached_tokens": 700},
            },
        )
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=response)
        )
        completion = make_client().complete(_messages(), model=PRICED_MODEL)
        assert completion.cached_prompt_tokens == 700
        assert completion.cache_write_tokens is None
        [row] = read_calls(isolated_home)
        assert row["cached_tokens"] == 700
        assert row["cache_write_tokens"] is None

    @respx.mock
    def test_anthropic_top_level_shape(self, isolated_home: Path) -> None:
        response = dict(
            CHAT_RESPONSE,
            usage={
                "prompt_tokens": 1000,
                "completion_tokens": 500,
                "cache_read_input_tokens": 600,
                "cache_creation_input_tokens": 250,
            },
        )
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=response)
        )
        completion = make_client().complete(_messages(), model=PRICED_MODEL)
        assert completion.cached_prompt_tokens == 600
        assert completion.cache_write_tokens == 250
        [row] = read_calls(isolated_home)
        assert row["cached_tokens"] == 600
        assert row["cache_write_tokens"] == 250

    @respx.mock
    def test_absent_cache_usage_stays_null(self, isolated_home: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=CHAT_RESPONSE)
        )
        completion = make_client().complete(_messages(), model=PRICED_MODEL)
        assert completion.cached_prompt_tokens is None  # "said nothing" != "measured miss"
        [row] = read_calls(isolated_home)
        assert row["cached_tokens"] is None

    def test_aggregate_sums_cache_columns(self) -> None:
        meter = Meter()
        with meter.context(agent="developer"):
            meter.record(model="m", kind="complete", status="ok", latency_ms=1,
                         prompt_tokens=1000, cached_tokens=600, cache_write_tokens=100)
            meter.record(model="m", kind="complete", status="ok", latency_ms=1,
                         prompt_tokens=1000, cached_tokens=400)
        [row] = meter.aggregate(by="agent")
        assert row["cached_tokens"] == 1000
        assert row["cache_write_tokens"] == 100
        assert row["prompt_tokens"] == 2000
