"""LLM judge: verdict parsing (mocked) + the cross-family self-preference guard."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import respx

from agentkeel.client import Client
from agentkeel.evals.judge import Judge, JudgePool, model_family, resolve_judge_pool
from agentkeel.registry import ModelEntry, Registry

BASE = "https://openrouter.ai/api/v1"


def _response(payload: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "judge/model",
            "choices": [{"message": {"role": "assistant", "content": json.dumps(payload)},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 20, "cost": 0.0002},
        },
    )


class TestModelFamily:
    def test_provider_prefix_is_the_family(self) -> None:
        assert model_family("anthropic/claude-haiku-4.5") == "anthropic"
        assert model_family("openai/gpt-5-mini") == "openai"


class TestJudgePool:
    def test_picks_first_cross_family_judge(self) -> None:
        pool = JudgePool(["openai/gpt-5-mini", "google/gemini-2.5-flash"])
        assert pool.judge_for("openai/gpt-5") == "google/gemini-2.5-flash"
        assert pool.judge_for("google/gemini-2.5-pro") == "openai/gpt-5-mini"

    def test_no_cross_family_judge_returns_none(self) -> None:
        pool = JudgePool(["openai/gpt-5-mini"])
        assert pool.judge_for("openai/gpt-5") is None

    def test_resolve_falls_back_to_registry_mid_tier(self, tmp_path: Path) -> None:
        registry = Registry(cache_path=tmp_path / "c.json")
        registry._entries = {
            "mid/a": ModelEntry(id="mid/a", tier="mid"),
            "cheap/b": ModelEntry(id="cheap/b", tier="cheap"),
        }
        from agentkeel.evals.suite import JudgeConfig, Suite, Task

        suite = Suite(
            name="s", scoring="judge", judge=JudgeConfig(dimensions=["x"], models=[]),
            rubric_text="r", tasks=[Task(id="t", input="i", golden="g")],
        )
        assert resolve_judge_pool(suite, registry).models == ["mid/a"]


class TestJudgeScoring:
    @respx.mock
    def test_scores_mean_over_dimensions(self) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=_response(
                {
                    "coverage_score": 4, "coverage_justification": "covers the main points",
                    "faithfulness_score": 5, "faithfulness_justification": "well grounded",
                }
            )
        )
        judge = Judge(
            Client("sk-or-test", backoff_base_s=0), model="judge/model",
            dimensions=["coverage", "faithfulness"], rubric="RUBRIC",
        )
        result = judge.score(task_input="transcript", output="a summary", golden="reference")
        assert result.score == 0.9  # mean(4,5)=4.5 -> /5
        assert result.passed is True
        assert result.detail["mean"] == 4.5
        assert result.detail["dimensions"]["coverage"]["justification"] == "covers the main points"
        assert result.detail["judge_model"] == "judge/model"

    @respx.mock
    def test_dimension_with_space_maps_to_safe_key(self) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=_response(
                {"no_hallucination_score": 3, "no_hallucination_justification": "ok"}
            )
        )
        judge = Judge(
            Client("sk-or-test", backoff_base_s=0), model="judge/model",
            dimensions=["no hallucination"], rubric="RUBRIC",
        )
        result = judge.score(task_input="t", output="o")
        assert result.detail["dimensions"]["no hallucination"]["score"] == 3

    @respx.mock
    def test_reference_included_only_when_configured(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(
            return_value=_response({"x_score": 4, "x_justification": "j"})
        )
        judge = Judge(
            Client("sk-or-test", backoff_base_s=0), model="judge/model",
            dimensions=["x"], rubric="RUBRIC", reference_in_prompt=False,
        )
        judge.score(task_input="t", output="o", golden="THE-REFERENCE")
        sent = json.loads(route.calls.last.request.content)
        assert "THE-REFERENCE" not in sent["messages"][-1]["content"]
