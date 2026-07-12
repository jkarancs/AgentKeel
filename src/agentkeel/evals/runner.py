"""The sweep runner: generate → score → persist, one (suite, task, model, sample) cell at a time.

``sweep(...)`` walks the grid, and for each cell:

1. resolves which **client** serves the model (the default OpenRouter client, or — the P7/P9
   seam — a per-endpoint client when the model entry carries a ``base_url``);
2. for judge suites, resolves the **cross-family judge** *first* and skips the cell with no
   spend if none exists (the self-preference guard, applied before paying to generate);
3. **generates** the contestant output (deterministic suites parse it; judge suites pass it to
   the judge), timing latency and reading token usage off the completion;
4. **persists** the scored cell to the eval store.

It is resumable — cells already scored ``ok``/``skipped`` for the run are skipped — and every
model call flows through the metered client under ``agent="evals", task=<suite>`` context, so
sweep spend shows up in ``agentkeel costs``. Nothing here is dry-run-special: the CLI implements
``--dry-run`` by handing us 2 cheap models and ``max_tasks_per_suite=3``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from agentkeel.agents.memory_curator import DuplicateVerdict
from agentkeel.client import Client
from agentkeel.errors import ProviderError
from agentkeel.evals.generation import contestant_messages
from agentkeel.evals.judge import Judge, JudgePool, resolve_judge_pool
from agentkeel.evals.scorers import ScoreResult, score_dedupe, score_structured
from agentkeel.evals.store import EvalStore
from agentkeel.evals.suite import Suite, Task
from agentkeel.registry import Registry
from agentkeel.types import Completion

logger = logging.getLogger(__name__)

ProgressFn = Callable[[str], None]


@dataclass
class SweepSummary:
    run_id: str
    dry_run: bool
    cells_total: int = 0
    scored: int = 0
    skipped_existing: int = 0
    skipped_self_judge: int = 0
    errored: int = 0
    models: list[str] = field(default_factory=list)
    suites: list[str] = field(default_factory=list)


def sweep(
    suites: list[Suite],
    models: list[str],
    *,
    client: Client,
    store: EvalStore,
    registry: Registry | None = None,
    samples_per_task: int = 1,
    run_id: str | None = None,
    dry_run: bool = False,
    max_tasks_per_suite: int | None = None,
    note: str | None = None,
    progress: ProgressFn | None = None,
) -> SweepSummary:
    """Run (or resume) a sweep of ``models`` over ``suites``. See module docstring."""
    return _Sweep(
        client=client,
        store=store,
        registry=registry or client.registry,
        samples_per_task=samples_per_task,
        max_tasks_per_suite=max_tasks_per_suite,
        progress=progress,
    ).run(suites, models, run_id=run_id, dry_run=dry_run, note=note)


class _Sweep:
    def __init__(
        self,
        *,
        client: Client,
        store: EvalStore,
        registry: Registry,
        samples_per_task: int,
        max_tasks_per_suite: int | None,
        progress: ProgressFn | None,
    ) -> None:
        self.client = client
        self.store = store
        self.registry = registry
        self.samples_per_task = samples_per_task
        self.max_tasks_per_suite = max_tasks_per_suite
        self.progress = progress or (lambda _msg: None)
        self._clients: dict[tuple[str, str], Client] = {}
        self._judges: dict[tuple[str, str], Judge] = {}

    def run(
        self,
        suites: list[Suite],
        models: list[str],
        *,
        run_id: str | None,
        dry_run: bool,
        note: str | None,
    ) -> SweepSummary:
        run_id = run_id or uuid4().hex
        summary = SweepSummary(
            run_id=run_id,
            dry_run=dry_run,
            models=list(models),
            suites=[suite.name for suite in suites],
        )
        self.store.start_run(
            run_id,
            suites=summary.suites,
            models=models,
            samples_per_task=self.samples_per_task,
            dry_run=dry_run,
            note=note,
        )
        done = self.store.done_cells(run_id)

        for suite in suites:
            if suite.scoring == "external":
                # Externally driven (e.g. AgentBosun's bosun-coding golden set): its own
                # harness writes the cells; the sweep just leaves it alone.
                self.progress(f"skip suite {suite.name} (externally driven)")
                continue
            tasks = self._tasks_for(suite)
            pool = resolve_judge_pool(suite, self.registry) if suite.needs_judge else None
            for task in tasks:
                for model in models:
                    for sample in range(self.samples_per_task):
                        summary.cells_total += 1
                        cell = (suite.name, task.id, model, sample)
                        if cell in done:
                            summary.skipped_existing += 1
                            continue
                        self._run_cell(run_id, suite, task, model, sample, pool, summary)
        self.progress(
            f"done: {summary.scored} scored, {summary.skipped_existing} already done, "
            f"{summary.skipped_self_judge} skipped (self-judge), {summary.errored} errored"
        )
        return summary

    def _run_cell(
        self,
        run_id: str,
        suite: Suite,
        task: Task,
        model: str,
        sample: int,
        pool: JudgePool | None,
        summary: SweepSummary,
    ) -> None:
        label = f"{suite.name}/{task.id} · {model}"
        # Self-preference guard, before spending: skip a judge cell with no cross-family judge.
        judge_model = pool.judge_for(model) if pool else None
        if suite.needs_judge and judge_model is None:
            self.store.record_result(
                run_id=run_id, suite=suite.name, task_id=task.id, model=model, sample=sample,
                status="skipped", error="no cross-family judge available (self-preference guard)",
            )
            summary.skipped_self_judge += 1
            self.progress(f"skip {label} (no cross-family judge)")
            return

        try:
            with self.client.meter.context(run_id=run_id, agent="evals", task=suite.name):
                output, completion = self._generate(suite, task, model)
                result, judge_used = self._score(suite, task, output, judge_model)
        except (ProviderError, ValidationError, KeyError) as exc:
            self.store.record_result(
                run_id=run_id, suite=suite.name, task_id=task.id, model=model, sample=sample,
                status="error", error=f"{type(exc).__name__}: {exc}",
            )
            summary.errored += 1
            self.progress(f"ERR  {label}: {type(exc).__name__}")
            return

        self.store.record_result(
            run_id=run_id, suite=suite.name, task_id=task.id, model=model, sample=sample,
            status="ok", output=output, score=result.score, detail=result.detail,
            passed=result.passed,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            cost_usd=self._cost(model, completion),
            latency_ms=completion.latency_ms,
            judge_model=judge_used,
        )
        summary.scored += 1
        self.progress(f"ok   {label}: score={result.score:.2f}")

    # -- generation --------------------------------------------------------------

    def _generate(self, suite: Suite, task: Task, model: str) -> tuple[str, _TimedCompletion]:
        messages = contestant_messages(suite, task)
        response_format = _dedupe_response_format() if suite.scoring == "dedupe" else None
        client = self._client_for(model)
        started = time.perf_counter()
        completion = client.complete(
            messages,
            model=model,
            temperature=suite.generation.temperature,
            max_tokens=suite.generation.max_tokens,
            response_format=response_format,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return completion.text, _TimedCompletion(completion, elapsed_ms)

    # -- scoring -----------------------------------------------------------------

    def _score(
        self, suite: Suite, task: Task, output: str, judge_model: str | None
    ) -> tuple[ScoreResult, str | None]:
        if suite.scoring == "dedupe":
            verdict = DuplicateVerdict.model_validate_json(output)  # invalid JSON → error cell
            return score_dedupe(verdict.relation, task.golden), None
        if suite.scoring == "structured":
            return score_structured(output, task.metadata["schema"], task.golden), None
        judge = self._judge_for(suite, judge_model)  # judge_model guaranteed non-None here
        return judge.score(task_input=task.input, output=output, golden=task.golden), judge_model

    def _judge_for(self, suite: Suite, judge_model: str | None) -> Judge:
        assert judge_model is not None and suite.judge is not None  # guarded in _run_cell
        key = (suite.name, judge_model)
        if key not in self._judges:
            self._judges[key] = Judge(
                self.client,
                model=judge_model,
                dimensions=suite.judge.dimensions,
                rubric=suite.rubric_text or "",
                reference_in_prompt=suite.judge.reference_in_prompt,
            )
        return self._judges[key]

    # -- resources ---------------------------------------------------------------

    def _client_for(self, model: str) -> Client:
        """Default client, or a per-endpoint client for a self-hosted model entry (P7/P9 seam)."""
        entry = self.registry.get(model)
        if entry is None or not entry.base_url:
            return self.client
        provider = entry.provider or "openrouter"
        key = (entry.base_url, provider)
        if key not in self._clients:
            self._clients[key] = Client(
                provider=provider,
                base_url=entry.base_url,
                meter=self.client.meter,
                registry=self.registry,
            )
        return self._clients[key]

    def _cost(self, model: str, completion: _TimedCompletion) -> float | None:
        entry = self.registry.get(model)
        if entry is None:
            return None
        return entry.cost_usd(completion.prompt_tokens, completion.completion_tokens)

    def _tasks_for(self, suite: Suite) -> list[Task]:
        if self.max_tasks_per_suite is None:
            return suite.tasks
        return suite.tasks[: self.max_tasks_per_suite]


class _TimedCompletion:
    """A completion plus the wall-clock latency the runner measured for its cell."""

    def __init__(self, completion: Completion, latency_ms: float) -> None:
        self._completion = completion
        self.latency_ms = latency_ms

    @property
    def prompt_tokens(self) -> int | None:
        return self._completion.prompt_tokens

    @property
    def completion_tokens(self) -> int | None:
        return self._completion.completion_tokens


def _dedupe_response_format() -> dict[str, Any]:
    """The strict ``json_schema`` request for the curator's verdict — same shape the client's
    ``complete_structured`` builds, so the dedupe suite exercises the curator's real schema."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": DuplicateVerdict.__name__,
            "strict": True,
            "schema": DuplicateVerdict.model_json_schema(),
        },
    }
