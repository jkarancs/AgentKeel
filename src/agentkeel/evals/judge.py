"""LLM-as-judge: absolute 1–5 scoring per rubric dimension, with a self-preference guard.

The judge reads a written rubric (the suite's ``rubric.md``, whose header documents the
known biases — verbosity and self-preference) and scores one contestant output on each
dimension via :meth:`Client.complete_structured`, returning a score *and* a one-sentence
justification per dimension. The per-cell quality is the mean dimension score renormalized
to 0–1.

Self-preference guard (spec: *never scores its own outputs*): a :class:`JudgePool` is an
ordered list of mid-tier judges with distinct families; :meth:`JudgePool.judge_for` returns
the first judge whose family differs from the contestant. If no cross-family judge exists the
cell is skipped rather than scored by a relative — honest holes beat biased numbers.

The verdict schema is built *flat* (``<dim>_score`` / ``<dim>_justification`` fields) rather
than nested, so the strict ``json_schema`` request stays ``$ref``-free — the same shape the
P3 curator's verdicts proved works across OpenRouter providers.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, Field, create_model

from agentkeel.evals.scorers import ScoreResult
from agentkeel.types import Message

if TYPE_CHECKING:
    from agentkeel.client import Client
    from agentkeel.evals.suite import Suite
    from agentkeel.registry import Registry

logger = logging.getLogger(__name__)

_MAX_SCORE = 5
_PASS_THRESHOLD = 3.0  # mean dimension score at/above which a cell "passes"


def model_family(model_id: str) -> str:
    """The self-preference boundary: the provider prefix (``anthropic/claude-…`` → ``anthropic``).

    Self-preference bias is strongest within a provider's own family, so we treat the provider
    as the family and never let a judge score a contestant from the same provider.
    """
    return model_id.split("/", 1)[0].strip().lower()


class JudgePool:
    """Ordered mid-tier judges with distinct families; picks a cross-family judge per contestant."""

    def __init__(self, models: list[str]) -> None:
        self.models = list(dict.fromkeys(models))  # de-dupe, preserve order

    def families(self) -> set[str]:
        return {model_family(model) for model in self.models}

    def judge_for(self, contestant: str) -> str | None:
        """First pool judge whose family differs from ``contestant``; None → skip the cell."""
        contestant_family = model_family(contestant)
        for judge in self.models:
            if model_family(judge) != contestant_family:
                return judge
        return None


def resolve_judge_pool(suite: Suite, registry: Registry) -> JudgePool:
    """A suite's judge pool: its configured ``judge.models``, else the registry's mid tier."""
    if suite.judge and suite.judge.models:
        return JudgePool(suite.judge.models)
    return JudgePool([entry.id for entry in registry.by_tier("mid")])


class Judge:
    """One judge model scoring one suite's dimensions against its rubric."""

    def __init__(
        self,
        client: Client,
        *,
        model: str,
        dimensions: list[str],
        rubric: str,
        reference_in_prompt: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self.client = client
        self.model = model
        self.dimensions = list(dimensions)
        self.rubric = rubric
        self.reference_in_prompt = reference_in_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._keys = {dim: _safe_key(dim) for dim in self.dimensions}
        self._verdict_type = _verdict_model(self.dimensions, self._keys)

    def score(self, *, task_input: str, output: str, golden: str | None = None) -> ScoreResult:
        """Score one contestant ``output`` for one task; ``golden`` shown only as a reference."""
        messages = self._messages(task_input, output, golden)
        verdict = self.client.complete_structured(
            messages,
            model=self.model,
            output_type=self._verdict_type,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        dimensions = {
            dim: {
                "score": getattr(verdict, f"{key}_score"),
                "justification": getattr(verdict, f"{key}_justification"),
            }
            for dim, key in self._keys.items()
        }
        mean = sum(entry["score"] for entry in dimensions.values()) / len(dimensions)
        return ScoreResult(
            score=mean / _MAX_SCORE,
            passed=mean >= _PASS_THRESHOLD,
            detail={"judge_model": self.model, "mean": mean, "dimensions": dimensions},
        )

    def _messages(self, task_input: str, output: str, golden: str | None) -> list[Message]:
        dimension_list = "\n".join(f"- {dim}" for dim in self.dimensions)
        system = (
            "You are a rigorous, impartial evaluator. Score the CANDIDATE ANSWER against the "
            "rubric below, on each dimension, as an integer from 1 (poor) to 5 (excellent). "
            "Give a one-sentence justification per dimension citing concrete evidence. Judge only "
            "quality against the rubric — ignore length unless the rubric penalizes it, and do not "
            "reward an answer for resembling your own style.\n\n"
            f"Dimensions to score:\n{dimension_list}\n\n"
            f"=== RUBRIC ===\n{self.rubric.strip()}"
        )
        parts = [f"=== TASK GIVEN TO THE CANDIDATE ===\n{task_input.strip()}"]
        if self.reference_in_prompt and golden:
            parts.append(
                "=== REFERENCE ANSWER (a strong answer, for grounding — the candidate need not "
                f"match it verbatim) ===\n{golden.strip()}"
            )
        parts.append(f"=== CANDIDATE ANSWER (score this) ===\n{output.strip()}")
        return [
            Message(role="system", content=system),
            Message(role="user", content="\n\n".join(parts)),
        ]


def _safe_key(dimension: str) -> str:
    """Valid pydantic field stem for a dimension, e.g. 'no hallucination' -> no_hallucination."""
    key = re.sub(r"\W+", "_", dimension.strip().lower()).strip("_")
    return key or "dim"


def _verdict_model(dimensions: list[str], keys: dict[str, str]) -> type[BaseModel]:
    fields: dict[str, tuple[object, object]] = {}
    for dim in dimensions:
        key = keys[dim]
        fields[f"{key}_score"] = (Annotated[int, Field(ge=1, le=_MAX_SCORE)], ...)
        fields[f"{key}_justification"] = (str, ...)
    return create_model("JudgeVerdict", **fields)  # type: ignore[call-overload]
