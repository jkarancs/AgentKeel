"""AgentKeel: OpenRouter chat client with tool calls, structured outputs,
a model registry, and per-call cost telemetry."""

from agentkeel.client import DEFAULT_BASE_URL, Client
from agentkeel.errors import (
    AuthError,
    MissingKeyError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
    StructuredOutputError,
)
from agentkeel.mcp_client import MCPError, MCPToolset
from agentkeel.registry import ModelEntry, Registry
from agentkeel.runner import AgentRun, RunResult
from agentkeel.telemetry import Meter
from agentkeel.types import Completion, Message, ModelInfo, ToolCall

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_BASE_URL",
    "AgentRun",
    "AuthError",
    "Client",
    "Completion",
    "MCPError",
    "MCPToolset",
    "Message",
    "Meter",
    "MissingKeyError",
    "ModelEntry",
    "ModelInfo",
    "ProviderError",
    "ProviderTimeoutError",
    "RateLimitError",
    "Registry",
    "RunResult",
    "ServerError",
    "StructuredOutputError",
    "ToolCall",
]
