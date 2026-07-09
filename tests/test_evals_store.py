"""EvalStore persistence + resume logic against an isolated telemetry DB."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from agentkeel.evals.store import EvalStore
from agentkeel.telemetry import Meter


def _record(store: EvalStore, run_id: str, task: str, model: str, **kwargs) -> None:
    store.record_result(
        run_id=run_id, suite="s", task_id=task, model=model, sample=0, **kwargs
    )


class TestStore:
    def test_migration_creates_eval_tables(self, isolated_home: Path) -> None:
        EvalStore()
        with sqlite3.connect(isolated_home / "telemetry.db") as conn:
            tables = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )}
        assert {"calls", "eval_runs", "eval_results"} <= tables

    def test_meter_and_store_share_one_migrated_db(self, isolated_home: Path) -> None:
        # Whichever opens the DB first, both the calls table and eval tables must exist.
        Meter()  # applies migrations 1..2
        store = EvalStore()
        store.start_run("r1", suites=["s"], models=["m"], samples_per_task=1)
        assert store.latest_run_id() == "r1"

    def test_start_run_is_idempotent(self) -> None:
        store = EvalStore()
        store.start_run("r1", suites=["s"], models=["m"], samples_per_task=1, note="first")
        store.start_run("r1", suites=["s"], models=["m"], samples_per_task=1, note="second")
        runs = store.runs()
        assert len(runs) == 1 and runs[0]["note"] == "first"  # INSERT OR IGNORE keeps the first

    def test_record_and_read_back_parses_detail(self) -> None:
        store = EvalStore()
        store.start_run("r1", suites=["s"], models=["m"], samples_per_task=1)
        _record(
            store, "r1", "t1", "m", status="ok", output="hi", score=0.8, passed=True,
            detail={"dimensions": {"coverage": {"score": 4}}}, prompt_tokens=10,
            completion_tokens=5, cost_usd=0.001, latency_ms=123.4, judge_model="j",
        )
        [result] = store.results("r1")
        assert result.score == 0.8 and result.passed is True
        assert result.detail["dimensions"]["coverage"]["score"] == 4
        assert result.judge_model == "j" and result.latency_ms == 123.4

    def test_done_cells_includes_ok_and_skipped_not_error(self) -> None:
        store = EvalStore()
        store.start_run("r1", suites=["s"], models=["m"], samples_per_task=1)
        _record(store, "r1", "ok-task", "m", status="ok", score=1.0)
        _record(store, "r1", "skip-task", "m", status="skipped")
        _record(store, "r1", "err-task", "m", status="error", error="boom")
        done = store.done_cells("r1")
        assert ("s", "ok-task", "m", 0) in done
        assert ("s", "skip-task", "m", 0) in done
        assert ("s", "err-task", "m", 0) not in done  # errors are retried on resume

    def test_replace_on_conflict_keeps_one_row_per_cell(self) -> None:
        store = EvalStore()
        store.start_run("r1", suites=["s"], models=["m"], samples_per_task=1)
        _record(store, "r1", "t1", "m", status="error", error="boom")
        _record(store, "r1", "t1", "m", status="ok", score=0.9)  # resume overwrites
        results = store.results("r1")
        assert len(results) == 1 and results[0].status == "ok"
