"""The `agentkeel evals` CLI: list / estimate / run (dry-run) / report / calibrate, offline."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from agentkeel.cli import app
from agentkeel.evals.store import EvalStore

BASE = "https://openrouter.ai/api/v1"
DRY_RUN = ["evals", "run", "--suite", "structured-compliance", "--models", "m/a,m/b", "--dry-run"]


def seed_cache(home: Path, models: list[dict]) -> None:
    """Write a models_cache.json so Registry() has prices without a network refresh."""
    home.mkdir(parents=True, exist_ok=True)
    (home / "models_cache.json").write_text(
        json.dumps({"version": 1, "fetched_at": datetime.now(UTC).isoformat(), "models": models}),
        encoding="utf-8",
    )


def structured_completion(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={
        "model": "test/model",
        "choices": [{"message": {"role": "assistant", "content": '{"v": "acme"}'},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 8, "cost": 0.0001},
    })


class TestList:
    def test_lists_suites_and_flags_unapproved(self) -> None:
        result = CliRunner().invoke(app, ["evals", "list"])
        assert result.exit_code == 0, result.output
        assert "curator-dedupe" in result.output
        assert "structured-compliance" in result.output
        assert "vidsavant-summarization" in result.output
        assert "awaiting human review" in result.output  # draft goldens flagged


class TestEstimate:
    def test_projects_cost_with_prices(self, isolated_home: Path) -> None:
        seed_cache(isolated_home, [
            {"id": "google/gemini-2.5-flash-lite", "usd_per_mtok_in": 0.1, "usd_per_mtok_out": 0.4},
        ])
        result = CliRunner().invoke(
            app,
            ["evals", "estimate", "--suite", "structured-compliance",
             "--models", "google/gemini-2.5-flash-lite"],
        )
        assert result.exit_code == 0, result.output
        assert "projected total" in result.output

    def test_warns_on_unpriced_model(self, isolated_home: Path) -> None:
        result = CliRunner().invoke(
            app, ["evals", "estimate", "--suite", "curator-dedupe", "--models", "mystery/model"]
        )
        assert result.exit_code == 0
        assert "no registry price" in result.output


class TestRun:
    @respx.mock
    def test_dry_run_pipeline(self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=structured_completion)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        result = CliRunner().invoke(app, DRY_RUN)
        assert result.exit_code == 0, result.output
        assert "dry-run" in result.output and "scored" in result.output
        assert "evals report --run-id" in result.output
        # dry-run caps to 3 tasks/suite x 2 models = 6 scored cells
        store = EvalStore()
        run_id = store.latest_run_id()
        assert len(store.results(run_id)) == 6

    def test_real_run_requires_models(self, isolated_home: Path) -> None:
        result = CliRunner().invoke(app, ["evals", "run", "--suite", "curator-dedupe"])
        assert result.exit_code == 1
        assert "--models is required" in result.output


class TestReport:
    @respx.mock
    def test_report_after_dry_run(self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch,
                                  tmp_path: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=structured_completion)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        CliRunner().invoke(app, DRY_RUN)
        out = tmp_path / "rep"
        result = CliRunner().invoke(app, ["evals", "report", "--out", str(out)])
        assert result.exit_code == 0, result.output
        assert "wrote" in result.output and "Recommendation" in result.output
        assert (out / "report.md").exists()

    def test_report_with_no_runs_fails_cleanly(self, isolated_home: Path) -> None:
        result = CliRunner().invoke(app, ["evals", "report"])
        assert result.exit_code == 1
        assert "no eval runs" in result.output


class TestCalibrate:
    def test_reports_kappa_from_seeded_judge_cells(
        self, isolated_home: Path, tmp_path: Path
    ) -> None:
        store = EvalStore()
        store.start_run("r", suites=["vidsavant-summarization"], models=["m1", "m2"],
                        samples_per_task=1)
        for task, model, mean in [("t1", "m1", 4.5), ("t2", "m1", 2.0), ("t3", "m2", 5.0)]:
            store.record_result(
                run_id="r", suite="vidsavant-summarization", task_id=task, model=model, sample=0,
                status="ok", score=mean / 5, detail={"dimensions": {}, "mean": mean},
            )
        labels = tmp_path / "labels.json"
        labels.write_text(json.dumps({
            "suite": "vidsavant-summarization",
            "threshold": 3.5,
            "human": [
                {"task_id": "t1", "model": "m1", "score": 5},
                {"task_id": "t2", "model": "m1", "score": 2},
                {"task_id": "t3", "model": "m2", "score": 4},
            ],
        }), encoding="utf-8")
        result = CliRunner().invoke(app, ["evals", "calibrate", "--labels", str(labels)])
        assert result.exit_code == 0, result.output
        assert "Cohen's kappa" in result.output
        assert "paired outputs : 3" in result.output
        assert "TRUST" in result.output  # perfect pass/fail agreement -> kappa 1.0
