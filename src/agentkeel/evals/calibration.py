"""Judge calibration: do we trust the judge enough to act on the matrix?

A human blind-scores ~15 outputs; we compare those to the judge's scores two ways:

* **Cohen's κ** on the binarized pass/fail labels — chance-corrected agreement. Raw
  agreement % flatters a judge when one label dominates (rate everything "pass" and you
  agree with a lenient human 90% of the time by luck); κ subtracts that expected-by-chance
  agreement, so it is the honest number to gate the sweep on (the spec's ≥ 0.4 bar).
* **Spearman ρ** on the raw scores — does the judge *rank* outputs the way the human does,
  even if its absolute scale is shifted?

Both are implemented from scratch (stdlib only) so this module — and the notebook that
reuses it — has no numpy/scipy dependency.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass
class Agreement:
    """Judge–human agreement over one set of co-scored outputs."""

    n: int
    threshold: float
    kappa: float
    spearman: float
    #: 2×2 counts of (judge pass/fail) × (human pass/fail).
    both_pass: int
    both_fail: int
    judge_pass_human_fail: int
    judge_fail_human_pass: int

    @property
    def raw_agreement(self) -> float:
        agree = self.both_pass + self.both_fail
        return agree / self.n if self.n else float("nan")


def binarize(scores: Sequence[float], threshold: float) -> list[bool]:
    """Pass/fail labels: a score at or above ``threshold`` passes."""
    return [score >= threshold for score in scores]


def cohens_kappa(rater_a: Sequence[bool], rater_b: Sequence[bool]) -> float:
    """Cohen's κ for two binary raters. Degenerate (both raters constant) → 1.0 iff they agree."""
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must have equal length")
    n = len(rater_a)
    if n == 0:
        raise ValueError("need at least one item to compute kappa")
    both_pass = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if a and b)
    both_fail = sum(1 for a, b in zip(rater_a, rater_b, strict=True) if not a and not b)
    p_observed = (both_pass + both_fail) / n
    a_pass = sum(rater_a) / n
    b_pass = sum(rater_b) / n
    p_expected = a_pass * b_pass + (1 - a_pass) * (1 - b_pass)
    denominator = 1 - p_expected
    if denominator == 0:  # both raters put everything in one class
        return 1.0 if p_observed == 1.0 else 0.0
    return (p_observed - p_expected) / denominator


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation (Pearson on average-tied ranks). Constant input → NaN."""
    if len(x) != len(y):
        raise ValueError("x and y must have equal length")
    if len(x) < 2:
        return float("nan")
    return _pearson(_ranks(x), _ranks(y))


def judge_human_agreement(
    judge_scores: Sequence[float],
    human_scores: Sequence[float],
    *,
    threshold: float,
) -> Agreement:
    """Full agreement report over paired judge/human scores at a pass/fail ``threshold``."""
    if len(judge_scores) != len(human_scores):
        raise ValueError("judge_scores and human_scores must have equal length")
    judge_pass = binarize(judge_scores, threshold)
    human_pass = binarize(human_scores, threshold)
    return Agreement(
        n=len(judge_scores),
        threshold=threshold,
        kappa=cohens_kappa(judge_pass, human_pass),
        spearman=spearman(judge_scores, human_scores),
        both_pass=sum(1 for j, h in zip(judge_pass, human_pass, strict=True) if j and h),
        both_fail=sum(1 for j, h in zip(judge_pass, human_pass, strict=True) if not j and not h),
        judge_pass_human_fail=sum(
            1 for j, h in zip(judge_pass, human_pass, strict=True) if j and not h
        ),
        judge_fail_human_pass=sum(
            1 for j, h in zip(judge_pass, human_pass, strict=True) if not j and h
        ),
    )


def _ranks(values: Sequence[float]) -> list[float]:
    """Average (fractional) 1-based ranks, so ties share the mean of their positions."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2 + 1  # positions i..j (0-based) → 1-based average rank
        for position in range(i, j + 1):
            ranks[order[position]] = average
        i = j + 1
    return ranks


def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    sxx = sum((value - mean_x) ** 2 for value in x)
    syy = sum((value - mean_y) ** 2 for value in y)
    sxy = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y, strict=True))
    if sxx == 0 or syy == 0:
        return float("nan")
    return sxy / math.sqrt(sxx * syy)
