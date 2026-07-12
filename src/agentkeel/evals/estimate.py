"""Cost projection for a sweep, printed for human approval *before* any paid call.

For every (suite, task, contestant) cell we approximate prompt tokens from the real rendered
prompt and completion tokens from the suite's output estimate, price them against the registry,
and — for judge suites — add the cross-family judge's own call. The output is a per-model and
grand total the human signs off on; the actual sweep must land within it (acceptance gate).

Estimates are deliberately conservative approximations (≈4 chars/token, full output estimate),
not a billing oracle — they exist to keep a surprise 10× out of the paid step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agentkeel.evals.generation import approx_tokens, contestant_messages, messages_tokens
from agentkeel.evals.judge import resolve_judge_pool
from agentkeel.evals.suite import Suite
from agentkeel.registry import Registry


@dataclass
class ModelEstimate:
    model: str
    cells: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_cost_usd: float = 0.0
    judge_cost_usd: float = 0.0
    priced: bool = True  # False when the model has no price in the registry

    @property
    def total_cost_usd(self) -> float:
        return self.generation_cost_usd + self.judge_cost_usd


@dataclass
class SweepEstimate:
    samples_per_task: int
    per_model: list[ModelEstimate] = field(default_factory=list)
    unpriced_models: list[str] = field(default_factory=list)
    unpriced_judges: list[str] = field(default_factory=list)

    @property
    def total_cost_usd(self) -> float:
        return sum(model.total_cost_usd for model in self.per_model)

    @property
    def total_cells(self) -> int:
        return sum(model.cells for model in self.per_model)


def estimate_sweep(
    suites: list[Suite],
    models: list[str],
    registry: Registry,
    *,
    samples_per_task: int = 1,
) -> SweepEstimate:
    """Project sweep cost across the (suites × tasks × models × samples) grid."""
    estimate = SweepEstimate(samples_per_task=samples_per_task)
    unpriced_judges: set[str] = set()
    for model in models:
        row = ModelEstimate(model=model)
        contestant_entry = registry.get(model)
        row.priced = _has_price(registry, model)
        for suite in suites:
            if suite.scoring == "external":
                continue  # its own harness generates + estimates; the sweep never pays here
            pool = resolve_judge_pool(suite, registry) if suite.needs_judge else None
            judge_model = pool.judge_for(model) if pool else None
            for task in suite.tasks:
                prompt_tokens = messages_tokens(contestant_messages(suite, task))
                completion_tokens = suite.generation.output_token_estimate
                for _ in range(samples_per_task):
                    row.cells += 1
                    row.prompt_tokens += prompt_tokens
                    row.completion_tokens += completion_tokens
                    row.generation_cost_usd += _cost(
                        contestant_entry, prompt_tokens, completion_tokens
                    )
                    if judge_model is not None:
                        j_prompt, j_completion = _judge_tokens(suite, task, completion_tokens)
                        row.judge_cost_usd += _cost(
                            registry.get(judge_model), j_prompt, j_completion
                        )
                        if not _has_price(registry, judge_model):
                            unpriced_judges.add(judge_model)
        estimate.per_model.append(row)
        if not row.priced:
            estimate.unpriced_models.append(model)
    estimate.unpriced_judges = sorted(unpriced_judges)
    return estimate


def _judge_tokens(suite: Suite, task, completion_tokens: int) -> tuple[int, int]:
    dimensions = suite.judge.dimensions if suite.judge else []
    # Judge sees rubric + task input + the candidate answer (~completion_tokens) + scaffolding.
    judge_prompt = (
        approx_tokens(suite.rubric_text)
        + approx_tokens(task.input)
        + completion_tokens
        + 80
    )
    # One score + one-sentence justification per dimension.
    judge_completion = 40 * len(dimensions) + 20
    return judge_prompt, judge_completion


def _cost(entry, prompt_tokens: int, completion_tokens: int) -> float:
    if entry is None:
        return 0.0
    cost = entry.cost_usd(prompt_tokens, completion_tokens)
    return cost if cost is not None else 0.0


def _has_price(registry: Registry, model: str) -> bool:
    entry = registry.get(model)
    return entry is not None and entry.usd_per_mtok_in is not None
