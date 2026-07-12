"""Eval suite format: a directory the runner sweeps models over.

A suite is a directory::

    <suite>/
        suite.yaml      # name, scoring type, prompt template, generation params, judge config
        rubric.md       # judge rubric (only when scoring == "judge")
        tasks/*.json    # one task per file: id, input, golden reference, metadata

Everything is pydantic-validated on load so a malformed suite fails loudly at
``agentkeel evals list`` time, never mid-sweep. Four scoring types — three the sweep
runner executes itself, deliberately mixed so the harness exercises both deterministic
and judge paths, plus ``external`` for suites driven by their own harness:

* ``dedupe`` — golden is a relation label (``duplicate``/``overlapping``/``distinct``);
  scored deterministically into precision/recall/F1. Reuses the P3 curator's
  ``DuplicateVerdict`` schema, so this suite also regression-gates the curator.
* ``structured`` — golden is a dict of expected field values; scored on
  schema-valid-JSON rate + field accuracy (the per-model tool-readiness canary).
* ``judge`` — golden is a reference answer; an LLM-as-judge scores 1–5 per rubric
  dimension. Goldens here start life ``approved: false`` (frontier-drafted, awaiting
  human edit) and must be reviewed before the numbers are trusted.
* ``external`` — task definitions live here (so ``evals list``/reports see them and
  results share ``eval_results``), but generation + scoring run in an external driver
  (AgentBosun's ``bosun-coding`` golden set: sandboxed patch + hidden verifier tests).
  The sweep runner and the cost estimator skip these suites.

Placeholder substitution in ``prompt_template`` is a literal ``.replace`` of the
tokens ``{input}``, ``{schema}``, ``{fields}`` — *not* ``str.format`` — because task
inputs (transcripts) and schemas contain their own braces and ``$``.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

logger = logging.getLogger(__name__)

Scoring = Literal["judge", "dedupe", "structured", "external"]
Relation = Literal["duplicate", "overlapping", "distinct"]

SUITES_DIR_ENV = "AGENTKEEL_SUITES_DIR"
_SUITE_FILE = "suite.yaml"


class SuiteError(ValueError):
    """A suite directory is missing, malformed, or internally inconsistent."""


class GenerationParams(BaseModel):
    """How contestants generate for this suite. Temperature 0 for v1 (reproducible sweeps)."""

    temperature: float = 0.0
    max_tokens: int = 1024
    #: Typical output size, used only by ``evals estimate`` to project cost before the paid sweep.
    #: Defaults to a fraction of ``max_tokens`` when unset.
    est_output_tokens: int | None = None

    @property
    def output_token_estimate(self) -> int:
        return self.est_output_tokens or min(self.max_tokens, 400)


class JudgeConfig(BaseModel):
    """Judge settings for a ``judge``-scored suite (ignored otherwise)."""

    dimensions: list[str] = Field(min_length=1)
    #: Ordered mid-tier judge pool with distinct families; the runner picks the first entry whose
    #: family differs from the contestant so a model never scores its own family. Empty → the
    #: runner falls back to the registry's mid tier.
    models: list[str] = []
    rubric: str = "rubric.md"
    #: Show the golden reference to the judge as a grounding aid (absolute scoring, not matching).
    reference_in_prompt: bool = True


class Task(BaseModel):
    """One scored item. ``golden``'s shape depends on the suite's scoring type."""

    id: str
    input: str
    golden: Any = None
    metadata: dict[str, Any] = {}
    #: Judge goldens are frontier-drafted then human-edited; unapproved ones are flagged so
    #: ``evals list``/reports can warn and a human can gate the sweep on review.
    approved: bool = True


class Suite(BaseModel):
    """A loaded, validated suite: config from ``suite.yaml`` + its tasks + rubric text."""

    name: str
    description: str = ""
    scoring: Scoring
    system_prompt: str | None = None
    prompt_template: str = "{input}"
    generation: GenerationParams = GenerationParams()
    judge: JudgeConfig | None = None

    # populated on load, not from yaml
    path: Path | None = None
    tasks: list[Task] = []
    rubric_text: str | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Suite:
        if self.scoring == "judge" and self.judge is None:
            raise ValueError("judge-scored suites need a [judge] config block")
        for task in self.tasks:
            self._check_golden(task)
        return self

    def _check_golden(self, task: Task) -> None:
        if self.scoring == "dedupe":
            if task.golden not in ("duplicate", "overlapping", "distinct"):
                raise ValueError(
                    f"task {task.id!r}: dedupe golden must be a relation label, got {task.golden!r}"
                )
            for side in ("left", "right"):
                if not isinstance(task.metadata.get(side), dict):
                    raise ValueError(
                        f"task {task.id!r}: dedupe tasks need metadata.{side} (a memory dict)"
                    )
        elif self.scoring == "structured":
            if not isinstance(task.golden, dict):
                raise ValueError(f"task {task.id!r}: structured golden must be a JSON object")
            if not isinstance(task.metadata.get("schema"), dict):
                raise ValueError(f"task {task.id!r}: structured tasks need metadata.schema")
        elif self.scoring == "judge" and task.golden is not None and not isinstance(
            task.golden, str
        ):
            raise ValueError(f"task {task.id!r}: judge golden must be a reference string or null")
        # "external": golden is unconstrained (usually null) — the external driver owns scoring.

    # -- helpers -----------------------------------------------------------------

    @property
    def needs_judge(self) -> bool:
        return self.scoring == "judge"

    @property
    def unapproved(self) -> list[Task]:
        """Judge goldens still awaiting human review — the sweep should be gated on these."""
        return [task for task in self.tasks if not task.approved]

    def render_prompt(self, task: Task) -> str:
        """The user-turn prompt for a contestant on this task (placeholder substitution)."""
        schema = task.metadata.get("schema")
        rendered = self.prompt_template
        rendered = rendered.replace("{input}", task.input)
        if schema is not None:
            rendered = rendered.replace("{schema}", json.dumps(schema, indent=2))
            rendered = rendered.replace("{fields}", ", ".join(schema))
        return rendered


# -- loading + discovery ---------------------------------------------------------------------


def default_suites_dir() -> Path:
    """Where suites live: ``$AGENTKEEL_SUITES_DIR`` if set, else the packaged ``suites/`` dir."""
    override = os.environ.get(SUITES_DIR_ENV)
    if override:
        return Path(override)
    return Path(str(files("agentkeel.evals").joinpath("suites")))


def discover_suites(root: Path | None = None) -> dict[str, Path]:
    """Map suite name → directory for every ``suite.yaml`` one level under ``root``."""
    root = root if root is not None else default_suites_dir()
    if not root.exists():
        return {}
    found: dict[str, Path] = {}
    for child in sorted(root.iterdir()):
        if (child / _SUITE_FILE).is_file():
            found[child.name] = child
    return found


def load_suite(path: Path) -> Suite:
    """Load and fully validate one suite directory."""
    path = Path(path)
    config_path = path / _SUITE_FILE
    if not config_path.is_file():
        raise SuiteError(f"no {_SUITE_FILE} in {path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise SuiteError(f"{config_path}: invalid YAML — {exc}") from exc
    if not isinstance(raw, dict):
        raise SuiteError(f"{config_path}: top level must be a mapping")

    tasks = _load_tasks(path)
    rubric_text = _load_rubric(path, raw)
    try:
        suite = Suite(**raw, path=path, tasks=tasks, rubric_text=rubric_text)
    except ValidationError as exc:
        raise SuiteError(f"{path.name}: {exc}") from exc
    if suite.name != path.name:
        logger.warning("suite name %r differs from its directory %r", suite.name, path.name)
    return suite


def load_all(root: Path | None = None, names: Iterable[str] | None = None) -> list[Suite]:
    """Load every discovered suite, or just ``names``. Raises if a requested name is unknown."""
    available = discover_suites(root)
    if names is None:
        selected = list(available)
    else:
        selected = list(names)
        missing = [name for name in selected if name not in available]
        if missing:
            raise SuiteError(
                f"unknown suite(s): {', '.join(missing)} — available: "
                f"{', '.join(sorted(available)) or '(none)'}"
            )
    return [load_suite(available[name]) for name in selected]


def _load_tasks(path: Path) -> list[Task]:
    tasks_dir = path / "tasks"
    if not tasks_dir.is_dir():
        raise SuiteError(f"{path.name}: no tasks/ directory")
    tasks: list[Task] = []
    seen: set[str] = set()
    for task_file in sorted(tasks_dir.glob("*.json")):
        try:
            payload = json.loads(task_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SuiteError(f"{task_file}: invalid JSON — {exc}") from exc
        try:
            task = Task.model_validate(payload)
        except ValidationError as exc:
            raise SuiteError(f"{task_file}: {exc}") from exc
        if task.id in seen:
            raise SuiteError(f"{path.name}: duplicate task id {task.id!r}")
        seen.add(task.id)
        tasks.append(task)
    if not tasks:
        raise SuiteError(f"{path.name}: tasks/ has no *.json files")
    return tasks


def _load_rubric(path: Path, raw: dict[str, Any]) -> str | None:
    judge = raw.get("judge") or {}
    rubric_name = judge.get("rubric", "rubric.md") if isinstance(judge, dict) else "rubric.md"
    rubric_path = path / rubric_name
    if rubric_path.is_file():
        return rubric_path.read_text(encoding="utf-8")
    if raw.get("scoring") == "judge":
        raise SuiteError(f"{path.name}: judge suite is missing its rubric file {rubric_name!r}")
    return None
