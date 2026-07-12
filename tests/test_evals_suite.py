"""Suite loading, validation, and discovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentkeel.evals.suite import (
    SuiteError,
    default_suites_dir,
    discover_suites,
    load_all,
    load_suite,
)


def _write_suite(root: Path, name: str, config: str, tasks: list[dict], rubric: str | None = None):
    suite_dir = root / name
    (suite_dir / "tasks").mkdir(parents=True)
    (suite_dir / "suite.yaml").write_text(config, encoding="utf-8")
    for index, task in enumerate(tasks):
        (suite_dir / "tasks" / f"{index:02d}.json").write_text(json.dumps(task), encoding="utf-8")
    if rubric is not None:
        (suite_dir / "rubric.md").write_text(rubric, encoding="utf-8")
    return suite_dir


class TestPackagedSuites:
    def test_seed_suites_load(self) -> None:
        suites = {suite.name: suite for suite in load_all()}
        assert {
            "curator-dedupe",
            "structured-compliance",
            "vidsavant-summarization",
            "vidsavant-summarization-long",
        } <= set(suites)

    def test_long_suite_mixes_real_and_synthetic(self) -> None:
        suite = next(s for s in load_all() if s.name == "vidsavant-summarization-long")
        sources = {t.metadata.get("source") for t in suite.tasks}
        assert sources == {"synthetic", "real"}
        # real-video tasks carry no human reference; synthetic ones do (flagged for review)
        assert any(t.golden is None and t.approved for t in suite.tasks)
        assert any(t.golden and not t.approved for t in suite.tasks)

    def test_dedupe_tasks_carry_memory_dicts(self) -> None:
        suite = next(s for s in load_all() if s.name == "curator-dedupe")
        task = suite.tasks[0]
        assert isinstance(task.metadata["left"], dict) and "body" in task.metadata["left"]
        assert task.golden in {"duplicate", "overlapping", "distinct"}

    def test_summarization_goldens_flagged_for_review(self) -> None:
        suite = next(s for s in load_all() if s.name == "vidsavant-summarization")
        assert suite.needs_judge
        assert len(suite.unapproved) == len(suite.tasks)  # all draft goldens


class TestExternalScoring:
    """P6: externally driven suites (AgentBosun's bosun-coding) load but never sweep."""

    def test_bosun_coding_suite_ships(self) -> None:
        suite = next(s for s in load_all() if s.name == "bosun-coding")
        assert suite.scoring == "external"
        assert not suite.needs_judge
        assert len(suite.tasks) >= 12
        assert {task.metadata.get("band") for task in suite.tasks} == {"S", "M", "L"}
        assert all(task.golden is None for task in suite.tasks)

    def test_external_suite_loads_without_rubric_or_golden(self, tmp_path: Path) -> None:
        _write_suite(
            tmp_path, "ext", "name: ext\nscoring: external\n",
            [{"id": "t1", "input": "do the thing", "metadata": {"band": "S"}}],
        )
        suite = load_suite(tmp_path / "ext")
        assert suite.scoring == "external"
        assert suite.tasks[0].golden is None


class TestLoadAndRender:
    def test_render_prompt_substitutes_input_and_schema(self, tmp_path: Path) -> None:
        _write_suite(
            tmp_path,
            "s",
            "name: s\nscoring: structured\nprompt_template: 'fields {fields} for {input}'\n",
            [{"id": "t1", "input": "TEXT", "golden": {"a": "x"},
              "metadata": {"schema": {"a": "string"}}}],
        )
        suite = load_suite(tmp_path / "s")
        assert suite.render_prompt(suite.tasks[0]) == "fields a for TEXT"

    def test_discovery_and_env_override(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_suite(
            tmp_path, "only", "name: only\nscoring: dedupe\n",
            [{"id": "d", "input": "x", "golden": "distinct",
              "metadata": {"left": {"id": "a"}, "right": {"id": "b"}}}],
        )
        monkeypatch.setenv("AGENTKEEL_SUITES_DIR", str(tmp_path))
        assert default_suites_dir() == tmp_path
        assert set(discover_suites()) == {"only"}
        assert load_all()[0].name == "only"


class TestValidation:
    def test_bad_dedupe_golden_rejected(self, tmp_path: Path) -> None:
        _write_suite(
            tmp_path, "bad", "name: bad\nscoring: dedupe\n",
            [{"id": "d", "input": "x", "golden": "not-a-relation",
              "metadata": {"left": {}, "right": {}}}],
        )
        with pytest.raises(SuiteError, match="relation label"):
            load_suite(tmp_path / "bad")

    def test_structured_requires_schema(self, tmp_path: Path) -> None:
        _write_suite(
            tmp_path, "bad", "name: bad\nscoring: structured\n",
            [{"id": "s", "input": "x", "golden": {"a": 1}, "metadata": {}}],
        )
        with pytest.raises(SuiteError, match="metadata.schema"):
            load_suite(tmp_path / "bad")

    def test_judge_suite_requires_rubric_file(self, tmp_path: Path) -> None:
        _write_suite(
            tmp_path, "bad",
            "name: bad\nscoring: judge\njudge:\n  dimensions: [x]\n",
            [{"id": "j", "input": "x", "golden": "ref"}],
        )  # no rubric.md
        with pytest.raises(SuiteError, match="rubric"):
            load_suite(tmp_path / "bad")

    def test_duplicate_task_id_rejected(self, tmp_path: Path) -> None:
        _write_suite(
            tmp_path, "dup", "name: dup\nscoring: dedupe\n",
            [
                {"id": "same", "input": "x", "golden": "distinct",
                 "metadata": {"left": {}, "right": {}}},
                {"id": "same", "input": "y", "golden": "distinct",
                 "metadata": {"left": {}, "right": {}}},
            ],
        )
        with pytest.raises(SuiteError, match="duplicate task id"):
            load_suite(tmp_path / "dup")

    def test_unknown_suite_name_raises(self) -> None:
        with pytest.raises(SuiteError, match="unknown suite"):
            load_all(names=["does-not-exist"])
