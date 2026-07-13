"""Per-call telemetry persisted to SQLite (stdlib ``sqlite3``).

Every ``complete``/``stream`` call lands one row in ``calls`` — successes,
failures, and cancelled streams alike. The schema is versioned via
``PRAGMA user_version`` with forward-only migrations. ``run_id``/``agent``/
``task`` attribution comes from a contextvar, so it survives async streaming:

    with meter.context(agent="vidsavant", task="summarize"):
        client.complete(...)

The default DB lives at ``~/.agentkeel/telemetry.db`` (redirect the whole state
dir with ``AGENTKEEL_HOME`` — tests must always do this).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentkeel.paths import agentkeel_home

_MIGRATIONS: dict[int, str] = {
    1: """
    CREATE TABLE calls (
        id                INTEGER PRIMARY KEY AUTOINCREMENT,
        ts                TEXT    NOT NULL,           -- ISO 8601, UTC
        run_id            TEXT,
        agent             TEXT,
        task              TEXT,
        model             TEXT    NOT NULL,
        kind              TEXT    NOT NULL,           -- complete | stream
        prompt_tokens     INTEGER,
        completion_tokens INTEGER,
        cost_usd          REAL,                       -- computed from registry prices
        provider_cost_usd REAL,                       -- native usage.cost when present
        latency_ms        REAL    NOT NULL,
        ttft_ms           REAL,                       -- streaming only
        status            TEXT    NOT NULL,           -- ok | error | cancelled
        error             TEXT
    );
    CREATE INDEX idx_calls_ts ON calls (ts);
    """,
    2: """
    -- Eval harness (P4). One row per sweep, one per scored (suite, task, model, sample) cell.
    -- Model calls the sweep makes still land in `calls` (via the metered client), so eval spend
    -- shows up in `agentkeel costs`; these tables add the scored-cell layer on top.
    CREATE TABLE eval_runs (
        run_id            TEXT PRIMARY KEY,
        ts                TEXT    NOT NULL,           -- ISO 8601, UTC
        suites            TEXT    NOT NULL,           -- JSON list of suite names
        models            TEXT    NOT NULL,           -- JSON list of contestant model ids
        samples_per_task  INTEGER NOT NULL,
        dry_run           INTEGER NOT NULL DEFAULT 0,
        note              TEXT
    );
    CREATE TABLE eval_results (
        id                INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id            TEXT    NOT NULL,
        ts                TEXT    NOT NULL,
        suite             TEXT    NOT NULL,
        task_id           TEXT    NOT NULL,
        model             TEXT    NOT NULL,           -- contestant
        sample            INTEGER NOT NULL DEFAULT 0,
        output            TEXT,                        -- the contestant's raw output
        score             REAL,                        -- 0..1 quality for this cell
        scores_json       TEXT,                        -- per-dimension / metric breakdown (JSON)
        passed            INTEGER,                     -- 0 | 1 | NULL
        prompt_tokens     INTEGER,
        completion_tokens INTEGER,
        cost_usd          REAL,
        latency_ms        REAL,
        status            TEXT    NOT NULL,            -- ok | error | skipped
        error             TEXT,
        judge_model       TEXT                         -- judge that scored this cell, if any
    );
    CREATE UNIQUE INDEX idx_eval_cell ON eval_results (run_id, suite, task_id, model, sample);
    CREATE INDEX idx_eval_run ON eval_results (run_id);
    """,
    3: """
    -- Prompt caching (P8). Cache-read/write token columns so hit rates and savings are
    -- queryable per agent/role. NULL = the provider reported nothing for that call.
    ALTER TABLE calls ADD COLUMN cached_tokens INTEGER;
    ALTER TABLE calls ADD COLUMN cache_write_tokens INTEGER;
    """,
}
SCHEMA_VERSION = max(_MIGRATIONS)

_GROUP_COLUMNS = ("model", "agent", "task")

_call_context: ContextVar[dict[str, str] | None] = ContextVar(
    "agentkeel_call_context", default=None
)


class Meter:
    """Records call rows and answers cost queries. Cheap to construct; opens a
    fresh connection per operation so it is safe across threads and event loops."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else agentkeel_home() / "telemetry.db"
        ensure_schema(self.db_path)

    # -- recording -------------------------------------------------------------

    def record(
        self,
        *,
        model: str,
        kind: str,
        status: str,
        latency_ms: float,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cached_tokens: int | None = None,
        cache_write_tokens: int | None = None,
        cost_usd: float | None = None,
        provider_cost_usd: float | None = None,
        ttft_ms: float | None = None,
        error: str | None = None,
    ) -> None:
        context = _call_context.get() or {}
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO calls (ts, run_id, agent, task, model, kind, prompt_tokens,
                                   completion_tokens, cached_tokens, cache_write_tokens,
                                   cost_usd, provider_cost_usd,
                                   latency_ms, ttft_ms, status, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(UTC).isoformat(),
                    context.get("run_id"),
                    context.get("agent"),
                    context.get("task"),
                    model,
                    kind,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    cache_write_tokens,
                    cost_usd,
                    provider_cost_usd,
                    latency_ms,
                    ttft_ms,
                    status,
                    error[:500] if error else None,
                ),
            )

    @contextmanager
    def context(
        self,
        *,
        run_id: str | None = None,
        agent: str | None = None,
        task: str | None = None,
    ) -> Iterator[None]:
        """Attribute calls made inside the block. Nested blocks merge (inner wins)."""
        merged = dict(_call_context.get() or {})
        provided = {"run_id": run_id, "agent": agent, "task": task}
        merged.update({key: value for key, value in provided.items() if value is not None})
        token = _call_context.set(merged)
        try:
            yield
        finally:
            _call_context.reset(token)

    # -- querying ----------------------------------------------------------------

    def aggregate(
        self, *, since: datetime | None = None, by: str | None = None
    ) -> list[dict[str, Any]]:
        """Cost/token totals, optionally grouped by ``model``/``agent``/``task``."""
        if by is not None and by not in _GROUP_COLUMNS:
            raise ValueError(f"can only group by one of {', '.join(_GROUP_COLUMNS)}")
        key = f"COALESCE({by}, '(none)')" if by else "'all'"
        where = ""
        params: tuple[Any, ...] = ()
        if since is not None:
            where = "WHERE ts >= ?"
            params = (since.astimezone(UTC).isoformat(),)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {key}                    AS key,
                       COUNT(*)                 AS calls,
                       SUM(prompt_tokens)       AS prompt_tokens,
                       SUM(completion_tokens)   AS completion_tokens,
                       SUM(cached_tokens)       AS cached_tokens,
                       SUM(cache_write_tokens)  AS cache_write_tokens,
                       SUM(cost_usd)            AS cost_usd,
                       SUM(provider_cost_usd)   AS provider_cost_usd
                FROM calls {where}
                GROUP BY key
                ORDER BY COALESCE(SUM(cost_usd), 0) DESC, key
                """,
                params,
            ).fetchall()
        columns = ("key", "calls", "prompt_tokens", "completion_tokens", "cached_tokens",
                   "cache_write_tokens", "cost_usd", "provider_cost_usd")
        return [dict(zip(columns, row, strict=True)) for row in rows]

    # -- internals ---------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)


def ensure_schema(db_path: str | Path) -> None:
    """Create the DB (and parent dir) if absent and apply any pending migrations.

    Shared by :class:`Meter` and the eval store so the single ``user_version`` migration
    chain — ``calls`` plus the P4 eval tables — is applied from one place, whichever opens
    the DB first.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        current = conn.execute("PRAGMA user_version").fetchone()[0]
        for version in sorted(_MIGRATIONS):
            if version > current:
                conn.executescript(_MIGRATIONS[version])
                conn.execute(f"PRAGMA user_version = {version}")
