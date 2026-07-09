# CLAUDE.md — conventions for developer agents

AgentKeel is a reusable Python library + CLI: OpenRouter chat client (retries, streaming,
tool calls, structured outputs), model registry, per-call cost telemetry (SQLite), and — from
P3 — the **agent platform**: a synchronous MCP toolset (`mcp_client.py`), an `AgentRun` runner
with an in-code tool allowlist + JSONL transcripts (`runner.py`), and agents under
`agentkeel.agents` (the Memory Curator). It implements P1 & P3 of the roadmap in
`c:\Git\ai-roadmap-specs`; later phases (evals, routing) build on it — keep the public API in
`__init__.py` deliberate and small (the curator stays in `agentkeel.agents`, off the top level).

## Session workflow

1. Read the phase spec in `c:\Git\ai-roadmap-specs` you are implementing; its
   **Out of scope** list is binding.
2. Implement with tests until the spec's **Acceptance** block passes.
3. Append implementation notes (deviations, decisions, quirks observed) to the phase spec's
   **Handoff** section.
4. Commit with a conventional message (`feat(p1): model registry`).

## Tooling

- **uv only, never pip.** `uv sync` to install, `uv add <pkg>` to add dependencies,
  `uv run agentkeel …` / `uv run pytest` / `uv run ruff check .` to run. Lockfile committed.
- Python ≥ 3.12. `src/` layout: code in `src/agentkeel/`, tests in `tests/`.
- Entry point: `agentkeel` (typer CLI) defined in `pyproject.toml`.

## Code standards

- Type hints everywhere; pydantic models for DTOs crossing module boundaries.
- `logging` (module-level loggers), never `print`; only `cli.py` writes to the terminal.
- No bare `except:`; catch specific exceptions and surface actionable messages.
- Telemetry schema changes are forward-only migrations in `telemetry._MIGRATIONS`
  (bump the version; never edit an existing migration).
- **Secrets** go through `agentkeel/keys.py` (OS keyring, service `agentkeel`; env-var
  fallback `<PROVIDER>_API_KEY` for CI/agents). Never write a secret to a file, a log
  line, the telemetry DB, or a test fixture.

## Testing

- `pytest`; **no network in tests** — mock all HTTP with `respx`. The only network the
  acceptance flow allows is `models refresh` (keyless) and one budgeted live smoke call.
- Tests must set `AGENTKEEL_HOME` to a tmp dir (autouse fixture in `conftest.py`) so no
  test ever touches `~/.agentkeel` — telemetry is on by default in the client.
- Tests must never touch the OS keyring — `conftest.py` swaps in an in-memory backend.

## Committing

- Commit on the user's behalf: one-line summary only (conventional prefix), never a multi-line body.
- When fixing something just committed, amend the previous commit rather than stacking fixups.
- Default branch is `main`.
