"""The `agentkeel evals` CLI: list / estimate / run / report / calibrate / pairwise, offline."""

from __future__ import annotations

import json
import re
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
            {"id": "deepseek/deepseek-v4-flash", "usd_per_mtok_in": 0.09, "usd_per_mtok_out": 0.18},
        ])
        result = CliRunner().invoke(
            app,
            ["evals", "estimate", "--suite", "structured-compliance",
             "--models", "deepseek/deepseek-v4-flash"],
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


def pairwise_verdict(request: httpx.Request) -> httpx.Response:
    """The judge always prefers the summary containing 'GOOD' (consistent across both orders)."""
    body = json.loads(request.content)
    assert body["response_format"]["json_schema"]["name"] == "PairwiseVerdict"
    user = body["messages"][-1]["content"]
    a = re.search(r"=== SUMMARY A ===\n(.*?)\n\n=== SUMMARY B ===", user, re.S).group(1)
    b = re.search(r"=== SUMMARY B ===\n(.*?)\n\nWhich", user, re.S).group(1)
    winner = "A" if "GOOD" in a else "B" if "GOOD" in b else "tie"
    return httpx.Response(200, json={
        "model": "j",
        "choices": [{"message": {"role": "assistant",
                                 "content": json.dumps({"winner": winner, "reason": "r"})},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cost": 0.0001},
    })


class TestPairwise:
    @respx.mock
    def test_ranks_models_and_reports_agreement(
        self, isolated_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=pairwise_verdict)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        # Seed a sweep run with summaries for 2 real long-suite tasks x 2 models.
        store = EvalStore()
        store.start_run("pr1", suites=["vidsavant-summarization-long"],
                        models=["good/m", "bad/m"], samples_per_task=1)
        for task in ("earnings-nimbus-q3", "tech-tcp-congestion"):
            store.record_result(run_id="pr1", suite="vidsavant-summarization-long", task_id=task,
                                model="good/m", sample=0, status="ok",
                                output="GOOD faithful summary [00:00].")
            store.record_result(run_id="pr1", suite="vidsavant-summarization-long", task_id=task,
                                model="bad/m", sample=0, status="ok", output="bad.")
        out = tmp_path / "rep"
        result = CliRunner().invoke(app, [
            "evals", "pairwise", "--suite", "vidsavant-summarization-long",
            "--judges", "openai/j1,google/j2", "--run-id", "pr1", "--out", str(out), "--yes",
        ])
        assert result.exit_code == 0, result.output
        assert "consensus ranking" in result.output
        assert "ranking rho" in result.output  # inter-judge agreement line
        # 'good/m' beats 'bad/m' for both judges -> ranked first in the consensus table
        assert result.output.index("good/m") < result.output.index("bad/m")
        assert (out / "pairwise-vidsavant-summarization-long.md").exists()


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
