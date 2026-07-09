"""Cohen's kappa + Spearman, from scratch (stdlib only)."""

from __future__ import annotations

import math

import pytest

from agentkeel.evals.calibration import (
    binarize,
    cohens_kappa,
    judge_human_agreement,
    spearman,
)


class TestKappa:
    def test_perfect_agreement(self) -> None:
        a = [True, False, True, False]
        assert cohens_kappa(a, a) == 1.0

    def test_total_disagreement_is_negative(self) -> None:
        assert cohens_kappa([True, False], [False, True]) == pytest.approx(-1.0)

    def test_known_value(self) -> None:
        # 2x2: both_pass=3, both_fail=4, judge_pass_human_fail=1, judge_fail_human_pass=2 (n=10)
        judge = [True] * 3 + [False] * 4 + [True] * 1 + [False] * 2
        human = [True] * 3 + [False] * 4 + [False] * 1 + [True] * 2
        # p_o=0.7; a_pass=0.4, h_pass=0.5; p_e=0.4*0.5+0.6*0.5=0.5; kappa=(0.7-0.5)/0.5=0.4
        assert cohens_kappa(judge, human) == pytest.approx(0.4)

    def test_degenerate_all_one_class_agree(self) -> None:
        assert cohens_kappa([True, True], [True, True]) == 1.0

    def test_degenerate_all_one_class_each_but_disagree(self) -> None:
        assert cohens_kappa([True, True], [False, False]) == 0.0

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError):
            cohens_kappa([True], [True, False])


class TestSpearman:
    def test_perfect_monotonic(self) -> None:
        assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)

    def test_perfect_inverse(self) -> None:
        assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)

    def test_ties_use_average_rank(self) -> None:
        # constant y -> undefined correlation -> NaN
        assert math.isnan(spearman([1, 2, 3], [5, 5, 5]))

    def test_monotonic_but_nonlinear_is_one(self) -> None:
        assert spearman([1, 2, 3, 4], [1, 4, 9, 16]) == pytest.approx(1.0)


class TestAgreement:
    def test_binarize(self) -> None:
        assert binarize([1, 3, 5], 3.5) == [False, False, True]

    def test_full_report(self) -> None:
        judge = [5, 4, 2, 1, 5]
        human = [4, 5, 1, 2, 5]
        agreement = judge_human_agreement(judge, human, threshold=3.5)
        assert agreement.n == 5
        assert agreement.both_pass == 3  # (5,4),(4,5),(5,5)
        assert agreement.both_fail == 2  # (2,1),(1,2)
        assert agreement.kappa == 1.0  # pass/fail labels agree on every item
        assert agreement.spearman == pytest.approx(0.6, abs=0.1)
        assert agreement.raw_agreement == 1.0
