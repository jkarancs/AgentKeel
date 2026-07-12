"""The sweep runner end-to-end with a mocked client: generate -> score -> persist, resume,
the self-preference skip, error cells, and the self-hosted base_url seam."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from agentkeel.client import Client
from agentkeel.evals.runner import sweep
from agentkeel.evals.store import EvalStore
from agentkeel.evals.suite import GenerationParams, JudgeConfig, Suite, Task
from agentkeel.registry import ModelEntry, Registry

BASE = "https://openrouter.ai/api/v1"


def _completion(content: str) -> dict:
    return {
        "model": "test/model",
        "choices": [
            {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 25, "cost": 0.0003},
    }


def responder(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    response_format = body.get("response_format")
    name = response_format["json_schema"]["name"] if response_format else None
    user = body["messages"][-1]["content"]

    if name == "DuplicateVerdict":
        relation = "duplicate" if "id: dupA" in user else "distinct"
        return httpx.Response(200, json=_completion(json.dumps({
            "relation": relation, "confidence": 0.95, "rationale": "r",
            "merged_title": "", "merged_description": "", "merged_body": "",
        })))
    if name == "JudgeVerdict":
        return httpx.Response(200, json=_completion(json.dumps(
            {"coverage_score": 4, "coverage_justification": "covers it"}
        )))
    if "EXTRACT_GOOD" in user:
        return httpx.Response(200, json=_completion('{"v": "acme"}'))
    if "EXTRACT_BAD" in user:
        return httpx.Response(200, json=_completion("not json at all"))
    if "summarize" in user:
        return httpx.Response(200, json=_completion("A grounded summary [00:00]."))
    raise AssertionError(f"unexpected request: {user[:80]}")


def make_registry(tmp_path: Path) -> Registry:
    registry = Registry(cache_path=tmp_path / "cache.json")
    registry._entries = {
        "cheap/a": ModelEntry(
            id="cheap/a", usd_per_mtok_in=0.1, usd_per_mtok_out=0.2, tier="cheap"
        ),
        "anthropic/claude-haiku-4.5": ModelEntry(
            id="anthropic/claude-haiku-4.5", usd_per_mtok_in=1.0, usd_per_mtok_out=2.0, tier="mid"
        ),
        "self/model": ModelEntry(
            id="self/model", usd_per_mtok_in=0.0, usd_per_mtok_out=0.0,
            base_url="https://selfhost.local/v1", provider="selfhost",
        ),
    }
    return registry


def dedupe_suite() -> Suite:
    def mem(mem_id: str) -> dict:
        return {"id": mem_id, "type": "skill", "title": mem_id, "description": "",
                "tags": [], "body": "b"}
    return Suite(
        name="dedupe", scoring="dedupe",
        generation=GenerationParams(max_tokens=1024),
        tasks=[
            Task(id="dup", input="x", golden="duplicate",
                 metadata={"left": mem("dupA"), "right": mem("dupB")}),
            Task(id="dist", input="x", golden="distinct",
                 metadata={"left": mem("distA"), "right": mem("distB")}),
        ],
    )


def structured_suite() -> Suite:
    return Suite(
        name="structured", scoring="structured",
        system_prompt="extract", prompt_template="{schema} {input}",
        tasks=[
            Task(id="good", input="EXTRACT_GOOD", golden={"v": "acme"},
                 metadata={"schema": {"v": "string"}}),
            Task(id="bad", input="EXTRACT_BAD", golden={"v": "acme"},
                 metadata={"schema": {"v": "string"}}),
        ],
    )


def judge_suite(models: list[str]) -> Suite:
    return Suite(
        name="judge", scoring="judge", system_prompt="sys", prompt_template="summarize {input}",
        judge=JudgeConfig(dimensions=["coverage"], models=models),
        rubric_text="RUBRIC",
        tasks=[Task(id="sum", input="a transcript", golden="ref")],
    )


def make_client() -> Client:
    return Client("sk-or-test", backoff_base_s=0)


class TestScoringPaths:
    @respx.mock
    def test_dedupe_cells_persist_predicted_relation(self, tmp_path: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=responder)
        store = EvalStore()
        summary = sweep(
            [dedupe_suite()], ["cheap/a"], client=make_client(), store=store,
            registry=make_registry(tmp_path),
        )
        assert summary.scored == 2 and summary.errored == 0
        results = {r.task_id: r for r in store.results(summary.run_id)}
        assert results["dup"].detail["predicted"] == "duplicate" and results["dup"].score == 1.0
        assert results["dist"].detail["predicted"] == "distinct" and results["dist"].score == 1.0
        assert results["dup"].cost_usd is not None and results["dup"].prompt_tokens == 50

    @respx.mock
    def test_structured_scores_valid_and_invalid(self, tmp_path: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=responder)
        store = EvalStore()
        summary = sweep(
            [structured_suite()], ["cheap/a"], client=make_client(), store=store,
            registry=make_registry(tmp_path),
        )
        results = {r.task_id: r for r in store.results(summary.run_id)}
        assert results["good"].score == 1.0 and results["good"].detail["schema_valid"] is True
        assert results["bad"].score == 0.0 and results["bad"].detail["schema_valid"] is False
        assert results["bad"].status == "ok"  # a bad answer is a scored 0, not an error

    @respx.mock
    def test_judge_cell_records_judge_model(self, tmp_path: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=responder)
        store = EvalStore()
        summary = sweep(
            [judge_suite(["openai/gpt-5-mini", "google/gemini-2.5-flash"])],
            ["anthropic/claude-haiku-4.5"], client=make_client(), store=store,
            registry=make_registry(tmp_path),
        )
        [result] = store.results(summary.run_id)
        assert result.score == 0.8  # coverage 4/5
        assert result.judge_model == "openai/gpt-5-mini"  # cross-family judge
        assert result.detail["dimensions"]["coverage"]["score"] == 4


class TestExternalSuites:
    @respx.mock
    def test_external_suite_is_skipped_without_spend_or_cells(self, tmp_path: Path) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(side_effect=responder)
        store = EvalStore()
        external = Suite(
            name="bosun-coding", scoring="external",
            tasks=[Task(id="s-01", input="fix it", metadata={"band": "S"})],
        )
        summary = sweep(
            [external, structured_suite()], ["cheap/a"],
            client=make_client(), store=store, registry=make_registry(tmp_path),
        )
        assert route.call_count == 2  # only the structured suite's two tasks
        assert summary.scored == 2
        assert all(r.suite == "structured" for r in store.results(summary.run_id))


class TestGuardsAndResume:
    @respx.mock(assert_all_called=False)
    def test_self_judge_skip_spends_nothing(self, tmp_path: Path) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(side_effect=responder)
        store = EvalStore()
        # Only judge is openai; contestant is openai -> no cross-family judge -> skip, no calls.
        summary = sweep(
            [judge_suite(["openai/gpt-5-mini"])], ["openai/gpt-5"],
            client=make_client(), store=store, registry=make_registry(tmp_path),
        )
        assert summary.skipped_self_judge == 1 and summary.scored == 0
        assert route.call_count == 0
        [result] = store.results(summary.run_id)
        assert result.status == "skipped"

    @respx.mock
    def test_resume_skips_already_scored_cells(self, tmp_path: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=responder)
        registry = make_registry(tmp_path)
        store = EvalStore()
        first = sweep([structured_suite()], ["cheap/a"], client=make_client(), store=store,
                      registry=registry)
        assert first.scored == 2
        second = sweep([structured_suite()], ["cheap/a"], client=make_client(), store=store,
                       registry=registry, run_id=first.run_id)
        assert second.scored == 0 and second.skipped_existing == 2

    @respx.mock
    def test_dry_run_caps_tasks_per_suite(self, tmp_path: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=responder)
        store = EvalStore()
        summary = sweep(
            [structured_suite()], ["cheap/a"], client=make_client(), store=store,
            registry=make_registry(tmp_path), max_tasks_per_suite=1, dry_run=True,
        )
        assert summary.cells_total == 1 and summary.scored == 1

    @respx.mock
    def test_invalid_dedupe_json_becomes_error_cell(self, tmp_path: Path) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion("this is not verdict json"))
        )
        store = EvalStore()
        summary = sweep([dedupe_suite()], ["cheap/a"], client=make_client(), store=store,
                        registry=make_registry(tmp_path))
        assert summary.errored == 2 and summary.scored == 0
        assert all(r.status == "error" for r in store.results(summary.run_id))


class TestSelfHostedSeam:
    @respx.mock
    def test_base_url_model_routes_to_its_endpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The self-hosted entry's provider gets its key the normal way (keys.py env fallback).
        monkeypatch.setenv("SELFHOST_API_KEY", "sk-self")
        # The default OpenRouter endpoint must NOT be hit; the self-hosted one must.
        selfhost = respx.post("https://selfhost.local/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_completion('{"v": "acme"}'))
        )
        default = respx.post(f"{BASE}/chat/completions").mock(side_effect=responder)
        store = EvalStore()
        summary = sweep(
            [structured_suite()], ["self/model"], client=make_client(), store=store,
            registry=make_registry(tmp_path),
        )
        assert summary.scored == 2
        assert selfhost.called and default.call_count == 0
