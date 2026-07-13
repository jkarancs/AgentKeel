# AgentKeel

OpenRouter chat client for Python with retries, streaming, **tool calls**,
**structured outputs**, a curated model registry (context, $/Mtok, tiers), and
per-call cost telemetry in SQLite. The keel of a small agent platform: agent
loops, eval runners, and routers bolt onto it.

```python
from agentkeel import Client, Message

client = Client()  # key from OS keyring or OPENROUTER_API_KEY; telemetry on by default

with client.meter.context(agent="demo", task="hello"):
    completion = client.complete(
        [Message(role="user", content="Say hi in five words.")],
        model="deepseek/deepseek-v4-flash",
    )
print(completion.text)                      # every call lands in ~/.agentkeel/telemetry.db
print(client.registry.get("deepseek/deepseek-v4-flash").tier)   # "cheap"
```

## Setup

```
uv sync
uv run agentkeel keys set openrouter      # or: export OPENROUTER_API_KEY=...
uv run agentkeel models refresh           # pull the catalog (keyless, free)
```

## CLI

```
agentkeel keys set|status [provider]      # OS keyring; env var fallback for CI/agents
agentkeel models list [--tier cheap|mid|frontier] [--all]
agentkeel models refresh
agentkeel costs [--since 7d] [--by model|agent|task]

agentkeel evals pairwise --suite <judge-suite> --judges m1,m2 [--run-id R] [--models a,b] [--exclude-task keynote] [--out DIR] [--yes]
```

## Notes

- Also speaks to any OpenAI-compatible endpoint: `Client(base_url=..., provider=...)`.
- `complete(..., tools=[...])` returns `Completion.tool_calls`; send results back with
  `Message.tool_result(call.id, "...")`.
- `complete_structured(..., output_type=MyModel)` validates into a pydantic model with
  one automatic repair attempt.
- All state lives under `~/.agentkeel` (override with `AGENTKEEL_HOME`).
- Dev: `uv run pytest` (no network), `uv run ruff check .`
