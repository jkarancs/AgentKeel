"""AgentKeel evals: task suites with golden answers, an LLM-as-judge, a model-sweeping runner,
and a price/performance matrix report.

The flow is: ``suite.load_all`` suites → ``estimate.estimate_sweep`` for human approval →
``runner.sweep`` (generate/score/persist) → ``report.build_report`` for the quality × cost ×
latency matrix.
"""

from agentkeel.evals.calibration import Agreement, cohens_kappa, judge_human_agreement, spearman
from agentkeel.evals.estimate import ModelEstimate, SweepEstimate, estimate_sweep
from agentkeel.evals.judge import Judge, JudgePool, model_family, resolve_judge_pool
from agentkeel.evals.pairwise import (
    PairwiseJudge,
    PairwiseStudy,
    compare_both_orders,
    run_pairwise_study,
)
from agentkeel.evals.report import ModelScore, SuiteReport, aggregate, build_report
from agentkeel.evals.runner import SweepSummary, sweep
from agentkeel.evals.scorers import ScoreResult, score_dedupe, score_structured
from agentkeel.evals.store import EvalResult, EvalStore
from agentkeel.evals.suite import (
    Suite,
    SuiteError,
    Task,
    default_suites_dir,
    discover_suites,
    load_all,
    load_suite,
)

__all__ = [
    "Agreement",
    "EvalResult",
    "EvalStore",
    "Judge",
    "JudgePool",
    "ModelEstimate",
    "ModelScore",
    "PairwiseJudge",
    "PairwiseStudy",
    "ScoreResult",
    "compare_both_orders",
    "run_pairwise_study",
    "Suite",
    "SuiteError",
    "SuiteReport",
    "SweepEstimate",
    "SweepSummary",
    "Task",
    "aggregate",
    "build_report",
    "cohens_kappa",
    "default_suites_dir",
    "discover_suites",
    "estimate_sweep",
    "judge_human_agreement",
    "load_all",
    "load_suite",
    "model_family",
    "resolve_judge_pool",
    "score_dedupe",
    "score_structured",
    "spearman",
    "sweep",
]
