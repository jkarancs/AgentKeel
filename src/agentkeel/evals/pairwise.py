"""Pairwise (A-vs-B) judging — the reliable alternative to absolute 1–5 scoring near the ceiling.

Absolute scoring saturates and disagrees judge-to-judge on near-tied outputs (measured, not
assumed: mid-tier vs frontier judges correlated at rho ~ 0.1 on the summarization suite). A
relative "which is better?" call is far more stable. This module:

* asks a judge to pick a winner for one ordered pair (:class:`PairwiseJudge`);
* cancels **position bias** by running each pair in *both* orders and only counting a decisive
  win when the judge picks the same summary both times (:func:`compare_both_orders`);
* aggregates verdicts into win-rates and a Bradley–Terry strength ranking; and
* measures **inter-judge agreement** — do two different-family judges produce the same verdicts
  and the same ranking? That agreement is the trust signal, with **no human in the loop**.

Only the judging is here; the experiment reuses already-generated summaries, so no contestant
regeneration is needed.
"""

from __future__ import annotations

import itertools
import logging
import statistics
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from agentkeel.errors import ProviderError
from agentkeel.evals.calibration import spearman
from agentkeel.types import Message

if TYPE_CHECKING:
    from agentkeel.client import Client
    from agentkeel.evals.suite import Suite

logger = logging.getLogger(__name__)

Outcome = Literal["A", "B", "tie"]


class PairwiseVerdict(BaseModel):
    """Which candidate summary is the better summary of the transcript."""

    winner: Literal["A", "B", "tie"]
    reason: str


class PairwiseJudge:
    """One judge model making relative A-vs-B calls against a rubric."""

    def __init__(
        self,
        client: Client,
        *,
        model: str,
        rubric: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        self.client = client
        self.model = model
        self.rubric = rubric
        self.temperature = temperature
        self.max_tokens = max_tokens

    def compare(self, task_input: str, summary_a: str, summary_b: str) -> PairwiseVerdict:
        """Judge one ordered pair (A shown first). Empty candidates are allowed (they lose)."""
        return self.client.complete_structured(
            self._messages(task_input, summary_a, summary_b),
            model=self.model,
            output_type=PairwiseVerdict,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

    def _messages(self, task_input: str, summary_a: str, summary_b: str) -> list[Message]:
        system = (
            "You compare two candidate summaries of the SAME video transcript and decide which is "
            "better, or 'tie' if genuinely indistinguishable. Judge in this priority order: (1) "
            "faithfulness — penalize any claim, figure, or name not supported by the transcript; "
            "(2) coverage of the main points across the whole video; (3) conciseness (no filler, "
            "no reward for length); (4) structure. Ignore which one is listed first. Give a "
            "one-sentence reason.\n\n=== RUBRIC ===\n" + self.rubric.strip()
        )
        user = (
            f"=== TRANSCRIPT ===\n{task_input.strip()}\n\n"
            f"=== SUMMARY A ===\n{summary_a.strip() or '(empty)'}\n\n"
            f"=== SUMMARY B ===\n{summary_b.strip() or '(empty)'}\n\n"
            "Which summary is better — A, B, or tie?"
        )
        return [Message(role="system", content=system), Message(role="user", content=user)]


def compare_both_orders(
    judge: PairwiseJudge, task_input: str, model_x: str, out_x: str, model_y: str, out_y: str
) -> tuple[str, bool]:
    """Compare X vs Y in both display orders; return (winner_model_or_'tie', consistent).

    A decisive win requires the judge to pick the same summary regardless of order. If the pick
    flips with order, that is position bias → recorded as a tie with ``consistent=False``.
    """
    first = judge.compare(task_input, out_x, out_y)  # A=X, B=Y
    second = judge.compare(task_input, out_y, out_x)  # A=Y, B=X
    pick_first = {"A": model_x, "B": model_y, "tie": "tie"}[first.winner]
    pick_second = {"A": model_y, "B": model_x, "tie": "tie"}[second.winner]
    if pick_first == pick_second and pick_first != "tie":
        return pick_first, True
    return "tie", pick_first == pick_second


@dataclass
class Verdict:
    task_id: str
    model_a: str
    model_b: str
    winner: str  # model id or "tie"
    consistent: bool  # False when the two orders disagreed (position bias)


@dataclass
class JudgeReport:
    judge: str
    models: list[str]
    verdicts: list[Verdict]
    win_rate: dict[str, float] = field(default_factory=dict)
    strength: dict[str, float] = field(default_factory=dict)  # Bradley–Terry
    flip_rate: float = 0.0  # share of pairs where order flipped the pick

    @property
    def ranking(self) -> list[str]:
        """Models best-first by Bradley–Terry strength (win-rate as tiebreak)."""
        return sorted(self.models, key=lambda m: (self.strength[m], self.win_rate[m]), reverse=True)


def summarize_judge(judge: str, models: list[str], verdicts: list[Verdict]) -> JudgeReport:
    """Aggregate one judge's verdicts into win-rates + a Bradley–Terry ranking."""
    report = JudgeReport(judge=judge, models=list(models), verdicts=verdicts)
    report.win_rate = _win_rates(models, verdicts)
    report.strength = bradley_terry(models, verdicts)
    report.flip_rate = (
        sum(1 for v in verdicts if not v.consistent) / len(verdicts) if verdicts else 0.0
    )
    return report


def _win_rates(models: list[str], verdicts: list[Verdict]) -> dict[str, float]:
    wins: dict[str, float] = defaultdict(float)
    games: dict[str, int] = defaultdict(int)
    for v in verdicts:
        games[v.model_a] += 1
        games[v.model_b] += 1
        if v.winner == "tie":
            wins[v.model_a] += 0.5
            wins[v.model_b] += 0.5
        else:
            wins[v.winner] += 1.0
    return {m: (wins[m] / games[m] if games[m] else 0.0) for m in models}


def bradley_terry(
    models: list[str], verdicts: list[Verdict], *, iters: int = 200
) -> dict[str, float]:
    """Bradley–Terry strengths (normalized to mean 1) via MM iteration; ties count as half-wins."""
    wins: dict[str, float] = {m: 0.0 for m in models}
    pair_games: dict[frozenset[str], float] = defaultdict(float)
    for v in verdicts:
        key = frozenset((v.model_a, v.model_b))
        pair_games[key] += 1.0
        if v.winner == "tie":
            wins[v.model_a] += 0.5
            wins[v.model_b] += 0.5
        else:
            wins[v.winner] += 1.0
    # Laplace smoothing keeps a model that won/lost everything finite.
    strength = {m: 1.0 for m in models}
    for _ in range(iters):
        updated = {}
        for m in models:
            denom = 0.0
            for other in models:
                if other == m:
                    continue
                n = pair_games.get(frozenset((m, other)), 0.0)
                if n:
                    denom += n / (strength[m] + strength[other])
            updated[m] = (wins[m] + 0.5) / (denom + 0.5 / strength[m]) if denom else strength[m]
        mean = sum(updated.values()) / len(updated)
        strength = {m: updated[m] / mean for m in models}
    return strength


def inter_judge_agreement(report_a: JudgeReport, report_b: JudgeReport) -> dict[str, float]:
    """Do two judges agree? Verdict-level agreement on shared pairs + ranking Spearman."""
    by_key_a = {(v.task_id, frozenset((v.model_a, v.model_b))): v.winner for v in report_a.verdicts}
    by_key_b = {(v.task_id, frozenset((v.model_a, v.model_b))): v.winner for v in report_b.verdicts}
    shared = set(by_key_a) & set(by_key_b)
    exact = sum(1 for k in shared if by_key_a[k] == by_key_b[k])
    # "no contradiction": they don't name opposite winners (tie vs a winner is not a contradiction)
    non_contradiction = sum(
        1 for k in shared
        if by_key_a[k] == by_key_b[k] or "tie" in (by_key_a[k], by_key_b[k])
    )
    models = report_a.models
    rank_a = {m: i for i, m in enumerate(report_a.ranking)}
    rank_b = {m: i for i, m in enumerate(report_b.ranking)}
    rho = spearman([rank_a[m] for m in models], [rank_b[m] for m in models])
    return {
        "pairs": float(len(shared)),
        "verdict_agreement": exact / len(shared) if shared else float("nan"),
        "non_contradiction": non_contradiction / len(shared) if shared else float("nan"),
        "ranking_spearman": rho,
    }


def unordered_pairs(models: list[str]) -> list[tuple[str, str]]:
    return list(itertools.combinations(models, 2))


# -- study orchestration + report (reuses already-generated summaries) -----------------------


@dataclass
class PairwiseStudy:
    suite: str
    run_id: str
    judges: list[str]
    models: list[str]
    tasks: list[str]
    reports: list[JudgeReport]
    #: (judge_a, judge_b, agreement metrics) for every judge pair.
    agreements: list[tuple[str, str, dict[str, float]]] = field(default_factory=list)

    def consensus_ranking(self) -> list[str]:
        """Models best-first by mean Bradley–Terry strength across judges."""
        mean = {m: statistics.mean(r.strength[m] for r in self.reports) for m in self.models}
        return sorted(self.models, key=lambda m: mean[m], reverse=True)


def run_pairwise_study(
    client: Client,
    *,
    suite: Suite,
    outputs: dict[tuple[str, str], str],
    models: list[str],
    judges: list[str],
    run_id: str = "",
    exclude_tasks: tuple[str, ...] = (),
    progress: Callable[[str], None] | None = None,
) -> PairwiseStudy:
    """Run every judge over all model pairs on each task (both orders) using stored ``outputs``."""
    emit = progress or (lambda _m: None)
    task_input = {task.id: task.input for task in suite.tasks}
    task_ids = sorted(
        {tid for (tid, _m) in outputs if tid in task_input} - set(exclude_tasks)
    )
    pairs = unordered_pairs(models)
    reports: list[JudgeReport] = []
    for judge_model in judges:
        judge = PairwiseJudge(client, model=judge_model, rubric=suite.rubric_text or "")
        verdicts: list[Verdict] = []
        with client.meter.context(agent="evals", task="pairwise"):
            for task_id in task_ids:
                for model_a, model_b in pairs:
                    out_a = outputs.get((task_id, model_a), "")
                    out_b = outputs.get((task_id, model_b), "")
                    try:
                        winner, consistent = compare_both_orders(
                            judge, task_input[task_id], model_a, out_a, model_b, out_b
                        )
                    except ProviderError as exc:
                        emit(f"ERR {judge_model} {task_id}: {type(exc).__name__}")
                        continue
                    verdicts.append(Verdict(task_id, model_a, model_b, winner, consistent))
        report = summarize_judge(judge_model, models, verdicts)
        reports.append(report)
        emit(f"{judge_model}: {len(verdicts)} pairs, flip-rate {report.flip_rate:.0%}")
    agreements = [
        (reports[i].judge, reports[j].judge, inter_judge_agreement(reports[i], reports[j]))
        for i, j in itertools.combinations(range(len(reports)), 2)
    ]
    return PairwiseStudy(
        suite=suite.name, run_id=run_id, judges=list(judges),
        models=list(models), tasks=task_ids, reports=reports, agreements=agreements,
    )


def render_pairwise_markdown(study: PairwiseStudy) -> str:
    lines = [
        f"# Pairwise study — `{study.suite}`",
        "",
        f"- Judges: {', '.join(study.judges)}",
        f"- Models: {', '.join(study.models)}",
        f"- Tasks: {len(study.tasks)}  ·  pairs/judge: "
        f"{len(study.reports[0].verdicts) if study.reports else 0}",
        "",
        "## Consensus ranking (mean Bradley–Terry strength)",
        "",
        "| # | model |",
        "|---|---|",
    ]
    for rank, model in enumerate(study.consensus_ranking(), 1):
        lines.append(f"| {rank} | `{model}` |")
    for report in study.reports:
        lines += [
            "",
            f"## Judge `{report.judge}` (position-bias flip rate {report.flip_rate:.0%})",
            "",
            "| # | model | win% | BT strength |",
            "|---|---|---|---|",
        ]
        for rank, model in enumerate(report.ranking, 1):
            win = f"{report.win_rate[model]:.0%}"
            lines.append(f"| {rank} | `{model}` | {win} | {report.strength[model]:.2f} |")
    lines += ["", "## Inter-judge agreement (no human)", ""]
    for judge_a, judge_b, agree in study.agreements:
        lines += [
            f"**`{judge_a}` vs `{judge_b}`**",
            f"- verdict agreement: {agree['verdict_agreement']:.0%}  ·  "
            f"non-contradiction: {agree['non_contradiction']:.0%}  ·  "
            f"ranking Spearman: {agree['ranking_spearman']:+.2f}",
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"
