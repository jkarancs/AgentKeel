"""DTOs crossing the client boundary: messages, tool calls, completions.

Wire format is the OpenAI chat-completions dialect (what OpenRouter speaks).
`to_wire()` / `from_wire()` convert between these models and raw payload dicts;
nothing outside this module builds payload message dicts by hand.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, model_validator

Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    """One tool invocation requested by the model.

    ``arguments`` is the parsed JSON object, or ``None`` when the model emitted
    arguments that are not valid JSON (it happens) — ``arguments_json`` always
    preserves the raw string so callers can echo it back or ask for a repair.
    """

    id: str
    name: str
    arguments_json: str
    arguments: dict[str, Any] | None

    @classmethod
    def from_wire(cls, item: dict[str, Any], *, index: int = 0) -> ToolCall:
        function = item.get("function") or {}
        raw = function.get("arguments") or ""
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict):
            parsed = None if raw else {}
        return cls(
            id=item.get("id") or f"call_{index}",
            name=function.get("name") or "",
            arguments_json=raw,
            arguments=parsed,
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments_json},
        }


class Message(BaseModel):
    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] | None = None  # assistant messages replaying prior tool calls
    tool_call_id: str | None = None  # role="tool" messages

    @model_validator(mode="after")
    def _check_shape(self) -> Message:
        if self.role == "tool":
            if not self.tool_call_id:
                raise ValueError("role='tool' messages need tool_call_id")
            if self.content is None:
                raise ValueError("role='tool' messages need content")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only assistant messages may carry tool_calls")
        if self.content is None and not self.tool_calls:
            raise ValueError("content may only be omitted on assistant tool-call messages")
        return self

    @classmethod
    def tool_result(cls, tool_call_id: str, content: str) -> Message:
        """The reply an agent sends back for one :class:`ToolCall`."""
        return cls(role="tool", tool_call_id=tool_call_id, content=content)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_call_id is not None:
            wire["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            wire["tool_calls"] = [call.to_wire() for call in self.tool_calls]
        return wire


class Completion(BaseModel):
    text: str
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    #: Prompt tokens served from the provider's prompt cache (a subset of ``prompt_tokens``);
    #: ``cache_write_tokens`` is what was written to the cache (Anthropic bills these extra).
    #: None = the provider reported nothing, 0 = it reported a miss.
    cached_prompt_tokens: int | None = None
    cache_write_tokens: int | None = None
    tool_calls: list[ToolCall] = []
    finish_reason: str | None = None

    def as_message(self) -> Message:
        """This completion as the assistant turn of the follow-up request."""
        return Message(
            role="assistant",
            content=self.text if (self.text or not self.tool_calls) else None,
            tool_calls=self.tool_calls or None,
        )


class ModelInfo(BaseModel):
    id: str
    name: str | None = None
    context_length: int | None = None
