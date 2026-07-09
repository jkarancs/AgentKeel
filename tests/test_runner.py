"""AgentRun: generic tool loop, max-steps, and the in-code allowlist rail.

The LLM is scripted with respx (no network); the tools are a real MCPToolset over the
fake MemoryHub server (real stdio dispatch).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import httpx
import pytest
import respx
from conftest import CURATION_STORE, fake_server_args, read_calls

from agentkeel.client import Client
from agentkeel.mcp_client import MCPToolset
from agentkeel.runner import AgentRun

BASE = "https://openrouter.ai/api/v1"


def _tool_call_response(name: str, arguments: dict, *, call_id: str = "call_1") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "test/model",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(arguments)},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        },
    )


def _stop_response(text: str = "done") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "test/model",
            "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 15, "completion_tokens": 4},
        },
    )


def make_client() -> Client:
    return Client("sk-or-test", backoff_base_s=0)


def toolset(python_exe: str) -> MCPToolset:
    return MCPToolset(python_exe, fake_server_args(), cwd=CURATION_STORE)


def make_run(client: Client, tools: MCPToolset, **kwargs) -> AgentRun:
    kwargs.setdefault("allowed_tools", {"list_memories", "search_memory", "get_memory"})
    return AgentRun(
        agent="test-agent", client=client, toolset=tools, model="test/model", **kwargs
    )


class TestGenericLoop:
    @respx.mock
    def test_dispatches_tool_then_stops(self, python_exe: str) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            side_effect=[
                _tool_call_response("list_memories", {"type": "skill"}),
                _stop_response("here are your skills"),
            ]
        )
        client = make_client()
        with toolset(python_exe) as tools, make_run(client, tools) as run:
            result = run.loop("you are a test agent", "list the skills")

        assert result.stop_reason == "stop"
        assert result.steps == 2
        tool_messages = [m for m in result.messages if m.role == "tool"]
        assert len(tool_messages) == 1
        returned = json.loads(tool_messages[0].content)
        assert all(item["type"] == "skill" for item in returned)

    @respx.mock
    def test_stops_at_max_steps(self, python_exe: str) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            side_effect=lambda request: _tool_call_response("list_memories", {})
        )
        client = make_client()
        with toolset(python_exe) as tools, make_run(client, tools, max_steps=3) as run:
            result = run.loop("sys", "loop forever")
        assert result.stop_reason == "max_steps"
        assert result.steps == 3


class TestAllowlist:
    @respx.mock
    def test_disallowed_tool_is_refused_and_logged(
        self, python_exe: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        # The model tries update_memory; it is NOT in the allowlist, so it must never reach the
        # server (whose update_memory would raise) — it is refused in code and the run continues.
        respx.post(f"{BASE}/chat/completions").mock(
            side_effect=[
                _tool_call_response("update_memory", {"id": "skill-async-python"}),
                _stop_response("ok, i won't"),
            ]
        )
        client = make_client()
        with (
            caplog.at_level(logging.WARNING, logger="agentkeel.runner"),
            toolset(python_exe) as tools,
            make_run(client, tools, allowed_tools={"list_memories"}) as run,
        ):
            result = run.loop("sys", "please update a memory")

        [tool_message] = [m for m in result.messages if m.role == "tool"]
        payload = json.loads(tool_message.content)
        assert "not permitted" in payload["error"]
        assert "update_memory" in payload["error"]
        assert result.stop_reason == "stop"
        assert any(
            "disallowed tool" in rec.message and "update_memory" in rec.message
            for rec in caplog.records
        )

    @respx.mock
    def test_refusal_recorded_in_transcript(self, python_exe: str) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            side_effect=[
                _tool_call_response("archive_memory", {"id": "x"}),
                _stop_response(),
            ]
        )
        client = make_client()
        with (
            toolset(python_exe) as tools,
            make_run(client, tools, allowed_tools={"list_memories"}) as run,
        ):
            run.loop("sys", "archive something")
            transcript_path = run.transcript_path

        events = [json.loads(line) for line in transcript_path.read_text().splitlines()]
        kinds = [event["kind"] for event in events]
        assert "tool_refused" in kinds
        refused = next(e for e in events if e["kind"] == "tool_refused")
        assert refused["name"] == "archive_memory"


class TestTranscriptAndTelemetry:
    @respx.mock
    def test_transcript_and_attribution(self, python_exe: str, isolated_home: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            side_effect=[
                _tool_call_response("list_memories", {}),
                _stop_response("done"),
            ]
        )
        client = make_client()
        with toolset(python_exe) as tools, make_run(client, tools) as run:
            run_id = run.run_id
            run.loop("sys", "go")
            transcript_path = run.transcript_path

        assert transcript_path.exists()
        events = [json.loads(line) for line in transcript_path.read_text().splitlines()]
        kinds = [event["kind"] for event in events]
        assert kinds[0] == "run_start"
        assert kinds[-1] == "run_end"
        assert "tool_call" in kinds and "tool_result" in kinds

        calls = read_calls(isolated_home)
        assert calls, "expected telemetry rows"
        assert all(row["agent"] == "test-agent" for row in calls)
        assert all(row["run_id"] == run_id for row in calls)
