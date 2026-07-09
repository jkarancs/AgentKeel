"""The agent runner: the platform seam every later agent reuses.

An :class:`AgentRun` is one invocation of one agent. It owns:

* a ``run_id`` and a telemetry context (``agent=…``) so every model call the run
  makes — the generic tool loop *and* an agent's own structured sub-tasks — is
  attributed together and shows up under ``agentkeel costs --by agent``;
* an **allowlist of callable tools**, enforced in code (:meth:`AgentRun.call_tool`),
  not in the prompt. A tool the agent is not allowed to call is refused and logged
  before it ever reaches the MCP server — so a prompt failure cannot make the memory
  curator call ``update_memory`` even though the server would permit it;
* a JSONL transcript of the run (assistant turns, tool calls, tool results, agent
  notes) written to ``runs/<run_id>.jsonl`` for debugging.

Use it as a context manager so the telemetry context is open and the transcript is
flushed even if the agent raises::

    with AgentRun(agent="memory-curator", client=client, toolset=tools,
                  model=model, allowed_tools=CURATOR_TOOLS) as run:
        run.loop(system_prompt, user_prompt)        # generic tool-calling loop
        # …or drive tools procedurally: run.call_tool("list_memories", {})
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from agentkeel.paths import runs_dir
from agentkeel.types import Message

if TYPE_CHECKING:
    from agentkeel.client import Client
    from agentkeel.mcp_client import MCPToolset

logger = logging.getLogger(__name__)

StopReason = Literal["stop", "max_steps"]


@dataclass
class RunResult:
    run_id: str
    agent: str
    steps: int
    stop_reason: StopReason
    messages: list[Message]


class ToolNotAllowedError(RuntimeError):
    """Raised by :meth:`AgentRun.require_tool` when strict allowlist checking is asked for."""


class AgentRun:
    def __init__(
        self,
        *,
        agent: str,
        client: Client,
        toolset: MCPToolset,
        model: str,
        allowed_tools: set[str] | list[str],
        max_steps: int = 20,
        run_id: str | None = None,
        transcript_dir: str | Path | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> None:
        self.agent = agent
        self.client = client
        self.toolset = toolset
        self.model = model
        self.allowed_tools = set(allowed_tools)
        self.max_steps = max_steps
        self.run_id = run_id or uuid4().hex
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._transcript_dir = Path(transcript_dir) if transcript_dir is not None else runs_dir()
        self._transcript: list[dict[str, Any]] = []
        self._context = None

    # -- lifecycle ---------------------------------------------------------------

    def __enter__(self) -> AgentRun:
        # Attribute every model call made in this block to run_id + agent. Uses the client's own
        # meter so client.complete()/complete_structured() rows carry the attribution.
        self._context = self.client.meter.context(run_id=self.run_id, agent=self.agent)
        self._context.__enter__()
        self._record(
            "run_start",
            model=self.model,
            allowed_tools=sorted(self.allowed_tools),
            available_tools=sorted(self.toolset.tool_names),
        )
        return self

    def __exit__(self, *exc: object) -> None:
        self._record("run_end", error=None if exc[0] is None else repr(exc[1]))
        try:
            self._write_transcript()
        finally:
            if self._context is not None:
                self._context.__exit__(*exc)
                self._context = None

    @contextmanager
    def task(self, name: str) -> Iterator[None]:
        """Sub-task attribution (``task=…``) nested under this run — one per curator pass."""
        with self.client.meter.context(task=name):
            self._record("task_start", task=name)
            yield
            self._record("task_end", task=name)

    # -- tools -------------------------------------------------------------------

    def tool_schemas(self) -> list[dict[str, Any]]:
        """The allowlisted subset of the server's tools, in OpenAI ``tools`` wire format."""
        return self.toolset.tool_schemas(include=self.allowed_tools)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """Dispatch one tool call — after the in-code allowlist check.

        A disallowed tool is refused (never dispatched) and the refusal is logged and recorded
        in the transcript; the caller/model gets a JSON error string it can react to. This is
        the hard safety rail: it holds regardless of what the prompt or the model does.
        """
        args = dict(arguments or {})
        if name not in self.allowed_tools:
            logger.warning(
                "agent %r attempted disallowed tool %r — refused (allowlist: %s)",
                self.agent,
                name,
                ", ".join(sorted(self.allowed_tools)) or "(none)",
            )
            self._record("tool_refused", name=name, arguments=args)
            return json.dumps(
                {"error": f"tool {name!r} is not permitted for agent {self.agent!r}"}
            )
        self._record("tool_call", name=name, arguments=args)
        content = self.toolset.call(name, args)
        self._record("tool_result", name=name, content=content)
        return content

    # -- generic loop ------------------------------------------------------------

    def loop(self, system_prompt: str, user_prompt: str) -> RunResult:
        """Plan → tool calls → results, until the model stops or ``max_steps`` is hit."""
        messages: list[Message] = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_prompt),
        ]
        schemas = self.tool_schemas()
        stop_reason: StopReason = "max_steps"
        steps = 0
        for step in range(self.max_steps):
            steps = step + 1
            completion = self.client.complete(
                messages,
                model=self.model,
                tools=schemas or None,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            messages.append(completion.as_message())
            self._record(
                "assistant",
                text=completion.text,
                tool_calls=[
                    {"id": call.id, "name": call.name, "arguments": call.arguments_json}
                    for call in completion.tool_calls
                ],
            )
            if not completion.tool_calls:
                stop_reason = "stop"
                break
            for call in completion.tool_calls:
                content = self.call_tool(call.name, call.arguments or {})
                messages.append(Message.tool_result(call.id, content))
        return RunResult(self.run_id, self.agent, steps, stop_reason, messages)

    # -- transcript --------------------------------------------------------------

    def note(self, kind: str, **fields: Any) -> None:
        """Record an agent-specific transcript event (e.g. a curator verdict)."""
        self._record(kind, **fields)

    def _record(self, kind: str, **fields: Any) -> None:
        self._transcript.append({"kind": kind, **fields})

    def _write_transcript(self) -> None:
        self._transcript_dir.mkdir(parents=True, exist_ok=True)
        path = self._transcript_dir / f"{self.run_id}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in self._transcript:
                handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        logger.debug("wrote run transcript: %s (%d events)", path, len(self._transcript))

    @property
    def transcript_path(self) -> Path:
        return self._transcript_dir / f"{self.run_id}.jsonl"
