"""Persistence for sweeps: the ``eval_runs`` / ``eval_results`` tables of the telemetry DB.

One :class:`EvalStore` wraps the same SQLite file the :class:`~agentkeel.telemetry.Meter`
uses (so model calls and scored cells share a home and ``AGENTKEEL_HOME`` redirects both).
Cells are written with ``INSERT OR REPLACE`` on the ``(run_id, suite, task_id, model, sample)``
unique key, and :meth:`done_cells` lets the runner skip cells already scored in a prior,
interrupted sweep — that is the whole of "resumable".
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentkeel.paths import agentkeel_home
from agentkeel.telemetry import ensure_schema

Cell = tuple[str, str, str, int]  # (suite, task_id, model, sample)

_RESULT_COLUMNS = (
    "run_id", "ts", "suite", "task_id", "model", "sample", "output", "score",
    "scores_json", "passed", "prompt_tokens", "completion_tokens", "cost_usd",
    "latency_ms", "status", "error", "judge_model",
)


@dataclass
class EvalResult:
    """One scored cell, as read back for reporting (``scores_json`` parsed into ``detail``)."""

    run_id: str
    suite: str
    task_id: str
    model: str
    sample: int
    output: str | None
    score: float | None
    detail: dict[str, Any]
    passed: bool | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float | None
    latency_ms: float | None
    status: str
    error: str | None
    judge_model: str | None


class EvalStore:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else agentkeel_home() / "telemetry.db"
        ensure_schema(self.db_path)

    # -- runs --------------------------------------------------------------------

    def start_run(
        self,
        run_id: str,
        *,
        suites: Iterable[str],
        models: Iterable[str],
        samples_per_task: int,
        dry_run: bool = False,
        note: str | None = None,
    ) -> None:
        """Record the sweep header (idempotent — resuming the same run_id leaves it intact)."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO eval_runs
                    (run_id, ts, suites, models, samples_per_task, dry_run, note)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    _now(),
                    json.dumps(list(suites)),
                    json.dumps(list(models)),
                    samples_per_task,
                    int(dry_run),
                    note,
                ),
            )

    def runs(self) -> list[dict[str, Any]]:
        """All sweep headers, newest first."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM eval_runs ORDER BY ts DESC, run_id").fetchall()
        return [_run_row(row) for row in rows]

    def latest_run_id(self) -> str | None:
        """The most recently started sweep, for ``report``/``resume`` defaults."""
        runs = self.runs()
        return runs[0]["run_id"] if runs else None

    # -- cells -------------------------------------------------------------------

    def record_result(
        self,
        *,
        run_id: str,
        suite: str,
        task_id: str,
        model: str,
        sample: int,
        status: str,
        output: str | None = None,
        score: float | None = None,
        detail: dict[str, Any] | None = None,
        passed: bool | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cost_usd: float | None = None,
        latency_ms: float | None = None,
        error: str | None = None,
        judge_model: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT OR REPLACE INTO eval_results ({", ".join(_RESULT_COLUMNS)})
                VALUES ({", ".join("?" * len(_RESULT_COLUMNS))})
                """,
                (
                    run_id,
                    _now(),
                    suite,
                    task_id,
                    model,
                    sample,
                    output,
                    score,
                    json.dumps(detail) if detail is not None else None,
                    None if passed is None else int(passed),
                    prompt_tokens,
                    completion_tokens,
                    cost_usd,
                    latency_ms,
                    status,
                    error[:500] if error else None,
                    judge_model,
                ),
            )

    def done_cells(self, run_id: str) -> set[Cell]:
        """Cells already scored deterministically for this run (``ok``/``skipped``) — resume skips
        these. ``error`` cells are intentionally excluded so a resume retries them."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT suite, task_id, model, sample FROM eval_results
                WHERE run_id = ? AND status IN ('ok', 'skipped')
                """,
                (run_id,),
            ).fetchall()
        return {(suite, task_id, model, sample) for suite, task_id, model, sample in rows}

    def results(self, run_id: str) -> list[EvalResult]:
        """All cells for a run, ordered, with ``scores_json`` parsed into ``detail``."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT * FROM eval_results WHERE run_id = ?
                ORDER BY suite, task_id, model, sample
                """,
                (run_id,),
            ).fetchall()
        return [_result_row(row) for row in rows]

    # -- internals ---------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _run_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "run_id": row["run_id"],
        "ts": row["ts"],
        "suites": json.loads(row["suites"]),
        "models": json.loads(row["models"]),
        "samples_per_task": row["samples_per_task"],
        "dry_run": bool(row["dry_run"]),
        "note": row["note"],
    }


def _result_row(row: sqlite3.Row) -> EvalResult:
    return EvalResult(
        run_id=row["run_id"],
        suite=row["suite"],
        task_id=row["task_id"],
        model=row["model"],
        sample=row["sample"],
        output=row["output"],
        score=row["score"],
        detail=json.loads(row["scores_json"]) if row["scores_json"] else {},
        passed=None if row["passed"] is None else bool(row["passed"]),
        prompt_tokens=row["prompt_tokens"],
        completion_tokens=row["completion_tokens"],
        cost_usd=row["cost_usd"],
        latency_ms=row["latency_ms"],
        status=row["status"],
        error=row["error"],
        judge_model=row["judge_model"],
    )
