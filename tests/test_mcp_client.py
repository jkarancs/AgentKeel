"""MCPToolset against a scripted fake stdio server — no network, real subprocess transport."""

from __future__ import annotations

import json

import pytest
from conftest import CURATION_STORE, fake_server_args

from agentkeel.mcp_client import MCPError, MCPToolset


def make_toolset(python_exe: str, store, **kwargs) -> MCPToolset:
    return MCPToolset(python_exe, fake_server_args(), cwd=store, **kwargs)


class TestLifecycleAndDiscovery:
    def test_lists_tools_as_openai_schemas(self, python_exe: str) -> None:
        with make_toolset(python_exe, CURATION_STORE) as tools:
            assert "list_memories" in tools.tool_names
            assert "add_memory" in tools.tool_names
            schemas = tools.tool_schemas()
        by_name = {s["function"]["name"]: s for s in schemas}
        search = by_name["search_memory"]
        assert search["type"] == "function"
        assert search["function"]["parameters"]["type"] == "object"
        assert "query" in search["function"]["parameters"]["properties"]

    def test_tool_schemas_filtered_by_include(self, python_exe: str) -> None:
        with make_toolset(python_exe, CURATION_STORE) as tools:
            names = {s["function"]["name"] for s in tools.tool_schemas(include={"list_tags"})}
        assert names == {"list_tags"}

    def test_startup_failure_raises_mcp_error(self, python_exe: str) -> None:
        bad = MCPToolset("this-command-does-not-exist-xyz", [], startup_timeout_s=10)
        with pytest.raises(MCPError):
            bad.__enter__()

    def test_call_before_start_raises(self, python_exe: str) -> None:
        tools = make_toolset(python_exe, CURATION_STORE)
        with pytest.raises(MCPError, match="not started"):
            tools.call("list_tags", {})

    def test_call_timeout_is_informative_and_marks_toolset_broken(self, python_exe: str) -> None:
        # A server stuck in a tool call must surface as a clear, timely MCPError (not a silent
        # 120s freeze then an empty message), and must poison the toolset so the next call fails
        # fast instead of queuing behind the stuck server.
        with make_toolset(python_exe, CURATION_STORE, call_timeout_s=0.5) as tools:
            with pytest.raises(MCPError, match="timed out after 0.5s"):
                tools.call("slow", {"seconds": 5})
            with pytest.raises(MCPError, match="unusable"):
                tools.call("list_tags", {})


class TestDispatch:
    def test_list_returns_single_json_array(self, python_exe: str) -> None:
        with make_toolset(python_exe, CURATION_STORE) as tools:
            raw = tools.call("list_memories", {"type": "skill"})
            parsed = json.loads(raw)  # one array, not FastMCP's per-item text blocks
        assert isinstance(parsed, list)
        assert all(item["type"] == "skill" for item in parsed)

    def test_call_json_parses_dict_result(self, python_exe: str) -> None:
        with make_toolset(python_exe, CURATION_STORE) as tools:
            tags = tools.call_json("list_tags", {})
            doc = tools.call_json("get_memory", {"id": "skill-async-python"})
        assert tags["python"] >= 1
        assert doc["id"] == "skill-async-python"
        assert "body" in doc

    def test_search_ranks_related_memory_first(self, python_exe: str) -> None:
        with make_toolset(python_exe, CURATION_STORE) as tools:
            hits = tools.call_json(
                "search_memory",
                {"query": "asyncio coroutines event loop concurrency python", "limit": 3},
            )
        ids = [hit["id"] for hit in hits]
        assert "skill-async-python" in ids or "skill-asyncio" in ids

    def test_server_error_result_is_text_not_json(self, python_exe: str) -> None:
        # update_memory always raises server-side; call() returns the message text,
        # call_json() surfaces it as an MCPError rather than silently returning junk.
        with make_toolset(python_exe, CURATION_STORE) as tools:
            text = tools.call("update_memory", {"id": "x"})
            assert "never be called" in text
            with pytest.raises(MCPError):
                tools.call_json("update_memory", {"id": "x"})
