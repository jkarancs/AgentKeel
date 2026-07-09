"""Report aggregation from a canned results DB + end-to-end markdown/PNG generation."""

from __future__ import annotations

from pathlib import Path

from agentkeel.evals.report import aggregate, build_report, infer_scoring
from agentkeel.evals.store import EvalStore

RUN = "run1"


def _cell(store: EvalStore, suite: str, task: str, model: str, score: float, detail: dict,
          cost: float, latency: float) -> None:
    store.record_result(
        run_id=RUN, suite=suite, task_id=task, model=model, sample=0, status="ok",
        output="o", score=score, detail=detail, cost_usd=cost, latency_ms=latency,
    )


def canned_store() -> EvalStore:
    store = EvalStore()
    store.start_run(
        RUN,
        suites=["curator-dedupe", "structured-compliance", "vidsavant-summarization"],
        models=["good/m", "cheap/m", "premium/m", "budget/m", "sum/x", "sum/y"],
        samples_per_task=1,
    )
    # dedupe: good/m is perfect (F1 1.0); cheap/m over-flags a distinct pair (F1 lower, cheaper).
    _cell(store, "curator-dedupe", "dup", "good/m", 1.0,
          {"predicted": "duplicate", "golden": "duplicate"}, 0.001, 120)
    _cell(store, "curator-dedupe", "dist", "good/m", 1.0,
          {"predicted": "distinct", "golden": "distinct"}, 0.001, 120)
    _cell(store, "curator-dedupe", "dup", "cheap/m", 1.0,
          {"predicted": "duplicate", "golden": "duplicate"}, 0.0002, 40)
    _cell(store, "curator-dedupe", "dist", "cheap/m", 0.0,
          {"predicted": "duplicate", "golden": "distinct"}, 0.0002, 40)
    # structured: budget/m nearly matches premium/m at a tenth of the cost.
    _cell(store, "structured-compliance", "t", "premium/m", 1.0, {"schema_valid": True}, 0.01, 200)
    _cell(store, "structured-compliance", "t", "budget/m", 0.98, {"schema_valid": True}, 0.001, 80)
    # judge: sum/y dominates sum/x (higher quality AND cheaper).
    _cell(store, "vidsavant-summarization", "s", "sum/x", 0.8,
          {"dimensions": {"coverage": {"score": 4, "justification": "j"}}, "mean": 4.0}, 0.02, 500)
    _cell(store, "vidsavant-summarization", "s", "sum/y", 0.9,
          {"dimensions": {"coverage": {"score": 5, "justification": "j"}}, "mean": 4.5}, 0.005, 300)
    return store


class TestInfer:
    def test_infer_scoring(self) -> None:
        assert infer_scoring({"predicted": "x", "golden": "y"}) == "dedupe"
        assert infer_scoring({"schema_valid": True}) == "structured"
        assert infer_scoring({"dimensions": {}}) == "judge"


class TestAggregate:
    def test_dedupe_f1_and_recommendation(self) -> None:
        reports = {r.suite: r for r in aggregate(canned_store().results(RUN))}
        dedupe = reports["curator-dedupe"]
        assert dedupe.scoring == "dedupe" and dedupe.quality_label == "F1 (dup)"
        by_model = {m.model: m for m in dedupe.models}
        assert by_model["good/m"].quality == 1.0
        assert round(by_model["cheap/m"].quality, 3) == 0.667  # P .5, R 1 -> F1 .667
        assert dedupe.best().model == "good/m"
        assert dedupe.recommended().model == "good/m"  # cheap/m too far below tolerance

    def test_structured_recommends_cheaper_within_tolerance(self) -> None:
        reports = {r.suite: r for r in aggregate(canned_store().results(RUN))}
        structured = reports["structured-compliance"]
        pick = structured.recommended(tolerance=0.03)
        assert pick.model == "budget/m"  # 0.98 within 0.03 of 1.0, and 10x cheaper
        assert structured.best().model == "premium/m"

    def test_judge_frontier_excludes_dominated(self) -> None:
        reports = {r.suite: r for r in aggregate(canned_store().results(RUN))}
        judge = reports["vidsavant-summarization"]
        assert judge.frontier == {"sum/y"}  # sum/x dominated on both axes
        assert judge.models[0].extra["judge_mean_5"] == 4.5  # best sorted first

    def test_pareto_keeps_both_when_neither_dominates(self) -> None:
        reports = {r.suite: r for r in aggregate(canned_store().results(RUN))}
        assert reports["curator-dedupe"].frontier == {"good/m", "cheap/m"}


class TestBuildReport:
    def test_writes_markdown_and_charts(self, tmp_path: Path) -> None:
        output = build_report(canned_store(), RUN, out_dir=tmp_path)
        assert output.markdown_path.exists()
        text = output.markdown_path.read_text(encoding="utf-8")
        assert "## Recommendation" in text
        assert "budget/m" in text and "good/m" in text
        assert len(output.chart_paths) == 3  # one scatter per suite
        assert all(path.exists() and path.stat().st_size > 0 for path in output.chart_paths)
        assert {r.suite for r in output.reports} == {
            "curator-dedupe", "structured-compliance", "vidsavant-summarization"
        }

    def test_defaults_to_latest_run(self, tmp_path: Path) -> None:
        store = canned_store()
        output = build_report(store, None, out_dir=tmp_path)
        assert output.run_id == RUN
