"""Cost-projection math for the sweep estimator."""

from __future__ import annotations

from pathlib import Path

from agentkeel.evals.estimate import estimate_sweep
from agentkeel.evals.suite import GenerationParams, JudgeConfig, Suite, Task
from agentkeel.registry import ModelEntry, Registry


def make_registry(tmp_path: Path) -> Registry:
    registry = Registry(cache_path=tmp_path / "cache.json")
    registry._entries = {
        "cheap/a": ModelEntry(
            id="cheap/a", usd_per_mtok_in=0.1, usd_per_mtok_out=0.2, tier="cheap"
        ),
        "mid/b": ModelEntry(id="mid/b", usd_per_mtok_in=1.0, usd_per_mtok_out=2.0, tier="mid"),
        "mid/judge": ModelEntry(
            id="mid/judge", usd_per_mtok_in=1.0, usd_per_mtok_out=2.0, tier="mid"
        ),
        "unpriced/x": ModelEntry(id="unpriced/x"),  # no prices
    }
    return registry


def structured_suite() -> Suite:
    return Suite(
        name="struct",
        scoring="structured",
        prompt_template="{schema} {input}",
        tasks=[
            Task(id="t1", input="hello", golden={"a": "x"}, metadata={"schema": {"a": "string"}}),
            Task(id="t2", input="world", golden={"a": "y"}, metadata={"schema": {"a": "string"}}),
        ],
    )


def judge_suite() -> Suite:
    return Suite(
        name="judge",
        scoring="judge",
        system_prompt="sys",
        prompt_template="summarize {input}",
        generation=GenerationParams(max_tokens=1024, est_output_tokens=100),
        judge=JudgeConfig(dimensions=["coverage", "faithfulness"], models=["mid/judge"]),
        rubric_text="RUBRIC TEXT",
        tasks=[Task(id="t1", input="a transcript", golden="a reference")],
    )


class TestEstimate:
    def test_external_suites_cost_nothing_here(self, tmp_path: Path) -> None:
        external = Suite(
            name="bosun-coding", scoring="external",
            tasks=[Task(id="s-01", input="fix it", metadata={"band": "S"})],
        )
        estimate = estimate_sweep(
            [external, structured_suite()], ["cheap/a"], make_registry(tmp_path)
        )
        assert estimate.total_cells == 2  # only the structured suite's tasks

    def test_cells_and_generation_cost(self, tmp_path: Path) -> None:
        estimate = estimate_sweep(
            [structured_suite()], ["cheap/a", "mid/b"], make_registry(tmp_path)
        )
        assert estimate.total_cells == 4  # 2 tasks x 2 models
        cheap = next(row for row in estimate.per_model if row.model == "cheap/a")
        assert cheap.cells == 2 and cheap.generation_cost_usd > 0
        assert cheap.judge_cost_usd == 0.0  # no judge on a structured suite

    def test_unpriced_model_flagged(self, tmp_path: Path) -> None:
        estimate = estimate_sweep([structured_suite()], ["unpriced/x"], make_registry(tmp_path))
        assert estimate.unpriced_models == ["unpriced/x"]

    def test_cross_family_judge_adds_cost(self, tmp_path: Path) -> None:
        estimate = estimate_sweep([judge_suite()], ["cheap/a"], make_registry(tmp_path))
        row = estimate.per_model[0]
        assert row.judge_cost_usd > 0  # cheap/a judged by mid/judge (different family)

    def test_same_family_judge_is_skipped_no_cost(self, tmp_path: Path) -> None:
        # contestant mid/b shares the 'mid' family with judge mid/judge -> guard skips it, $0 judge.
        estimate = estimate_sweep([judge_suite()], ["mid/b"], make_registry(tmp_path))
        assert estimate.per_model[0].judge_cost_usd == 0.0

    def test_samples_multiply_cells(self, tmp_path: Path) -> None:
        estimate = estimate_sweep(
            [structured_suite()], ["cheap/a"], make_registry(tmp_path), samples_per_task=3
        )
        assert estimate.total_cells == 6  # 2 tasks x 1 model x 3 samples
