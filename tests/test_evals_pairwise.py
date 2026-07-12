"""Pairwise aggregation + position-bias control (offline; a fake judge, no network)."""

from __future__ import annotations

from agentkeel.evals.pairwise import (
    PairwiseJudge,
    PairwiseVerdict,
    Verdict,
    bradley_terry,
    compare_both_orders,
    inter_judge_agreement,
    summarize_judge,
    unordered_pairs,
)

MODELS = ["m/a", "m/b", "m/c"]


class FakeJudge(PairwiseJudge):
    """A judge scripted by a map from (summary_a, summary_b) -> winner letter."""

    def __init__(self, script: dict[tuple[str, str], str]) -> None:
        self.script = script

    def compare(self, task_input: str, summary_a: str, summary_b: str) -> PairwiseVerdict:
        return PairwiseVerdict(winner=self.script[(summary_a, summary_b)], reason="scripted")


class TestPositionBias:
    def test_consistent_pick_is_decisive(self) -> None:
        # picks X whether X is shown first (A) or second (B)
        judge = FakeJudge({("x", "y"): "A", ("y", "x"): "B"})
        winner, consistent = compare_both_orders(judge, "t", "m/x", "x", "m/y", "y")
        assert winner == "m/x" and consistent is True

    def test_order_flip_becomes_tie(self) -> None:
        # always picks whatever is shown first -> pure position bias -> tie
        judge = FakeJudge({("x", "y"): "A", ("y", "x"): "A"})
        winner, consistent = compare_both_orders(judge, "t", "m/x", "x", "m/y", "y")
        assert winner == "tie" and consistent is False

    def test_genuine_tie(self) -> None:
        judge = FakeJudge({("x", "y"): "tie", ("y", "x"): "tie"})
        winner, consistent = compare_both_orders(judge, "t", "m/x", "x", "m/y", "y")
        assert winner == "tie" and consistent is True


class TestAggregation:
    def test_win_rates_and_ranking(self) -> None:
        # a beats b and c; b beats c
        verdicts = [
            Verdict("t1", "m/a", "m/b", "m/a", True),
            Verdict("t1", "m/a", "m/c", "m/a", True),
            Verdict("t1", "m/b", "m/c", "m/b", True),
        ]
        report = summarize_judge("j", MODELS, verdicts)
        assert report.win_rate["m/a"] == 1.0
        assert report.win_rate["m/c"] == 0.0
        assert report.ranking == ["m/a", "m/b", "m/c"]

    def test_ties_count_half(self) -> None:
        verdicts = [Verdict("t1", "m/a", "m/b", "tie", True)]
        report = summarize_judge("j", ["m/a", "m/b"], verdicts)
        assert report.win_rate == {"m/a": 0.5, "m/b": 0.5}

    def test_bradley_terry_orders_a_clear_winner_first(self) -> None:
        verdicts = [
            Verdict("t1", "m/a", "m/b", "m/a", True),
            Verdict("t2", "m/a", "m/b", "m/a", True),
            Verdict("t1", "m/a", "m/c", "m/a", True),
            Verdict("t1", "m/b", "m/c", "m/b", True),
        ]
        strength = bradley_terry(MODELS, verdicts)
        assert strength["m/a"] > strength["m/b"] > strength["m/c"]

    def test_flip_rate(self) -> None:
        verdicts = [
            Verdict("t1", "m/a", "m/b", "m/a", True),
            Verdict("t1", "m/a", "m/c", "tie", False),  # position-biased
        ]
        report = summarize_judge("j", MODELS, verdicts)
        assert report.flip_rate == 0.5


class TestInterJudge:
    def test_perfect_agreement(self) -> None:
        verdicts = [
            Verdict("t1", "m/a", "m/b", "m/a", True),
            Verdict("t1", "m/a", "m/c", "m/a", True),
            Verdict("t1", "m/b", "m/c", "m/b", True),
        ]
        a = summarize_judge("j1", MODELS, verdicts)
        b = summarize_judge("j2", MODELS, list(verdicts))
        agree = inter_judge_agreement(a, b)
        assert agree["verdict_agreement"] == 1.0
        assert agree["ranking_spearman"] == 1.0

    def test_opposite_judges_contradict(self) -> None:
        a = summarize_judge("j1", ["m/a", "m/b"], [Verdict("t1", "m/a", "m/b", "m/a", True)])
        b = summarize_judge("j2", ["m/a", "m/b"], [Verdict("t1", "m/a", "m/b", "m/b", True)])
        agree = inter_judge_agreement(a, b)
        assert agree["verdict_agreement"] == 0.0
        assert agree["non_contradiction"] == 0.0  # named opposite winners


def test_unordered_pairs() -> None:
    assert unordered_pairs(["a", "b", "c"]) == [("a", "b"), ("a", "c"), ("b", "c")]
