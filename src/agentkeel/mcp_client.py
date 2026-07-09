"""A synchronous facade over a stdio MCP server.

The platform speaks MCP: agents never import a tool provider directly, they call
tools over a spawned MCP server (for the memory curator: ``hub mcp`` with ``cwd``
set to the content repo). This module is the client half — spawn the server,
list its tools as OpenAI-format schemas for :class:`agentkeel.Client`, and
dispatch the model's ``tool_calls`` back over MCP.

The ``mcp`` SDK is async-only (``stdio_client`` and ``ClientSession`` are async
context managers whose anyio task groups must be entered and exited on one
task), but P1's :class:`~agentkeel.Client` is synchronous. So the session lives
on a dedicated background event-loop thread: one long-lived coroutine holds the
transport open while :meth:`MCPToolset.call` marshals individual ``call_tool``
coroutines onto that same loop and blocks for the result. Callers stay fully
synchronous and use it as a context manager::

    with MCPToolset.for_memoryhub(store) as tools:
        schemas = tools.tool_schemas()      # feed to Client.complete(tools=...)
        result = tools.call("search_memory", {"query": "asyncio"})
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import threading
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent, Tool

logger = logging.getLogger(__name__)

# Generous by default: a search-backed server (e.g. MemoryHub with a local embedding model)
# warms its native search stack on startup — a cold torch/model load is tens of seconds and
# must fit inside the readiness wait, or __enter__ would time out before the server is ready.
DEFAULT_STARTUP_TIMEOUT_S = 120.0
DEFAULT_CALL_TIMEOUT_S = 120.0


class MCPError(RuntimeError):
    """The MCP server could not be started, or a dispatch failed at the transport level.

    A *tool* returning an error result (server-side ``ToolError``) is not this — that
    text is returned to the caller so the model can react to it.
    """


class MCPToolset:
    """Sync handle on one spawned stdio MCP server.

    Constructed with the server command; enter the context manager to spawn it and
    discover its tools. Not thread-safe for concurrent calls — a curation run drives
    tools one at a time.
    """

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        startup_timeout_s: float = DEFAULT_STARTUP_TIMEOUT_S,
        call_timeout_s: float = DEFAULT_CALL_TIMEOUT_S,
    ) -> None:
        self.command = command
        self.args = list(args or [])
        self.cwd = str(cwd) if cwd is not None else None
        self.env = env
        self.startup_timeout_s = startup_timeout_s
        self.call_timeout_s = call_timeout_s

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._stop_event: asyncio.Event | None = None
        self._serve_future: Future[None] | None = None
        self._tools: list[Tool] = []
        # Set once a call times out: the server stopped responding, so the session may have an
        # abandoned in-flight request. We refuse further calls rather than pile more on top.
        self._broken = False

    # -- construction helpers ----------------------------------------------------

    @classmethod
    def for_memoryhub(
        cls, store: str | Path, *, command: str | None = None, **kwargs: Any
    ) -> MCPToolset:
        """A toolset over a MemoryHub content repo, served by ``hub mcp`` (cwd = store).

        ``command`` defaults to the store's own venv ``hub`` if present, else ``hub``
        on PATH — the config is resolved by walking up from the server's cwd.
        """
        store_path = Path(store)
        resolved = command or _default_hub_command(store_path)
        return cls(resolved, ["mcp"], cwd=store_path, **kwargs)

    # -- lifecycle ---------------------------------------------------------------

    def __enter__(self) -> MCPToolset:
        self._broken = False
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="mcp-toolset-loop", daemon=True
        )
        self._thread.start()

        ready: Future[None] = Future()
        self._serve_future = asyncio.run_coroutine_threadsafe(self._serve(ready), self._loop)
        try:
            ready.result(timeout=self.startup_timeout_s)
        except FutureTimeoutError as exc:
            self.__exit__(None, None, None)
            raise MCPError(
                f"MCP server {self.command!r} was not ready within {self.startup_timeout_s:g}s "
                "— it may be loading a model/index on startup; raise startup_timeout_s, or check "
                "the server command"
            ) from exc
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        loop = self._loop
        if loop is None:
            return
        if self._stop_event is not None and not loop.is_closed():
            loop.call_soon_threadsafe(self._stop_event.set)
        if self._serve_future is not None:
            try:
                self._serve_future.result(timeout=self.startup_timeout_s)
            except Exception as exc:  # noqa: BLE001 — teardown must not mask the real error
                logger.debug("MCP server teardown raised: %s", exc)
        if not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=self.startup_timeout_s)
        if not loop.is_closed():
            loop.close()
        self._loop = None
        self._thread = None
        self._session = None
        self._stop_event = None
        self._serve_future = None

    async def _serve(self, ready: Future[None]) -> None:
        """Hold the transport open on the loop until asked to stop; signal ``ready`` once tools
        are listed, or hand the startup exception to the waiting thread."""
        self._stop_event = asyncio.Event()
        params = StdioServerParameters(
            command=self.command, args=self.args, cwd=self.cwd, env=self.env
        )
        try:
            async with AsyncExitStack() as stack:
                read, write = await stack.enter_async_context(stdio_client(params))
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                listed = await session.list_tools()
                self._session = session
                self._tools = list(listed.tools)
                ready.set_result(None)
                await self._stop_event.wait()
        except Exception as exc:  # noqa: BLE001 — relay startup failure to __enter__
            if not ready.done():
                ready.set_exception(MCPError(f"MCP server {self.command!r} failed to start: {exc}"))
            else:
                logger.debug("MCP session ended with error: %s", exc)

    # -- tools -------------------------------------------------------------------

    @property
    def tool_names(self) -> list[str]:
        return [tool.name for tool in self._tools]

    def tool_schemas(self, *, include: set[str] | None = None) -> list[dict[str, Any]]:
        """The server's tools in OpenAI ``tools`` wire format, filtered to ``include`` if given."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.inputSchema or {"type": "object", "properties": {}},
                },
            }
            for tool in self._tools
            if include is None or tool.name in include
        ]

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """Dispatch one tool call over MCP and return its result as a string.

        On success this is canonical JSON of the tool's structured result (so a list
        result is one JSON array, not FastMCP's one-text-block-per-item) — clean for both
        the model in the generic loop and for :meth:`call_json`. A server-side tool error
        comes back as its message text (with ``isError`` logged) so the model can adapt;
        transport failures raise :class:`MCPError`.
        """
        if self._loop is None or self._session is None:
            raise MCPError("MCPToolset is not started — use it as a context manager")
        if self._broken:
            raise MCPError(
                "MCPToolset is unusable after a prior call timed out — start a fresh toolset"
            )
        session = self._session
        future = asyncio.run_coroutine_threadsafe(
            session.call_tool(name, arguments or {}), self._loop
        )
        try:
            result = future.result(timeout=self.call_timeout_s)
        except FutureTimeoutError as exc:
            # The server stopped responding. Cancel the abandoned request so it can't land on a
            # later call's turn, and mark the toolset broken so callers fail fast instead of each
            # queuing another N-second wait behind a server that is stuck (e.g. a model load).
            future.cancel()
            self._broken = True
            raise MCPError(
                f"MCP call to {name!r} timed out after {self.call_timeout_s:g}s — the server "
                "stopped responding (it may be stuck loading a model or index). The toolset is "
                "now unusable; start a fresh run."
            ) from exc
        except Exception as exc:
            raise MCPError(f"MCP call to {name!r} failed: {exc}") from exc
        if result.isError:
            text = _result_text(result.content)
            logger.warning("MCP tool %r returned an error result: %s", name, text)
            return text
        payload = _structured_payload(result)
        if payload is not None:
            return json.dumps(payload, ensure_ascii=False, default=str)
        return _result_text(result.content)

    def call_json(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """:meth:`call`, parsed. Raises :class:`MCPError` if the result was not JSON
        (e.g. the tool errored) so read failures surface instead of being mistaken for data."""
        text = self.call(name, arguments)
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise MCPError(f"tool {name!r} did not return JSON: {text[:200]}") from exc


def _structured_payload(result: Any) -> Any:
    """The tool's structured result, unwrapping FastMCP's ``{"result": …}`` envelope.

    FastMCP wraps non-object returns (a list, a scalar) under a single ``result`` key
    because a JSON-schema top level must be an object; dict returns pass through as-is.
    Returns ``None`` when the server sent no structured content.
    """
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict) and set(structured.keys()) == {"result"}:
        return structured["result"]
    return structured


def _result_text(content: list[Any]) -> str:
    """Concatenate the text blocks of a CallToolResult; non-text blocks note their type."""
    parts: list[str] = []
    for block in content:
        if isinstance(block, TextContent):
            parts.append(block.text)
        else:
            parts.append(f"[{getattr(block, 'type', 'non-text')} content]")
    return "\n".join(parts)


def _default_hub_command(store: Path) -> str:
    """Prefer the store's own venv ``hub`` (it has the memoryhub[mcp] extra), else PATH."""
    for candidate in (
        store / ".venv" / "Scripts" / "hub.exe",
        store / ".venv" / "bin" / "hub",
    ):
        if candidate.exists():
            return str(candidate)
    on_path = shutil.which("hub")
    if on_path:
        return on_path
    raise MCPError(
        f"no 'hub' executable found for store {store} — install memoryhub[mcp] in the store's "
        "venv, or pass an explicit command"
    )
