"""The matrix + recommendation report — the phase deliverable.

Reads a run's scored cells back from the store and answers the exit question: *which model
should each agent job use, and what does it cost?* It produces:

* a **recommendation table** (per agent job: recommended model, quality delta vs the best model,
  and $/1k tasks) — the cheapest model within a quality tolerance of the best;
* per suite, a **quality × cost scatter** (log-x cost, Pareto frontier marked) as a PNG;
* a **latency table**; and the markdown that stitches it together with the charts embedded.

Aggregation is pure and deterministic (unit-tested from a canned results DB); only chart
rendering needs matplotlib, imported lazily so the rest of the CLI never pays for it.

The per-suite quality metric follows the suite's scoring type, inferred from the stored cell
detail so the report never has to re-read the (possibly since-edited) suite files:

* dedupe → duplicate-class **F1**; structured → **field accuracy** (+ schema-valid rate);
  judge → **mean dimension score** renormalized to 0–1 (+ the raw 1–5 mean).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentkeel.evals.store import EvalResult, EvalStore

logger = logging.getLogger(__name__)

#: Cheapest model within this absolute quality gap of the best still counts as "good enough".
DEFAULT_TOLERANCE = 0.03

#: Friendly names for the recommendation table's "agent job" column.
_JOB_NAMES = {
    "vidsavant-summarization": "vidsavant-summarize",
    "curator-dedupe": "curator-dedupe",
    "structured-compliance": "structured tasks",
}


@dataclass
class ModelScore:
    model: str
    n: int
    quality: float | None
    quality_label: str
    cost_per_task: float | None
    latency_ms: float | None
    errors: int
    skipped: int
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def cost_per_1k(self) -> float | None:
        return None if self.cost_per_task is None else self.cost_per_task * 1000.0


@dataclass
class SuiteReport:
    suite: str
    scoring: str
    quality_label: str
    models: list[ModelScore]  # sorted best quality first
    frontier: set[str]

    def best(self) -> ModelScore | None:
        rated = [m for m in self.models if m.quality is not None]
        return max(rated, key=lambda m: m.quality) if rated else None

    def recommended(self, tolerance: float = DEFAULT_TOLERANCE) -> ModelScore | None:
        """Cheapest model within ``tolerance`` of the best quality (ties → higher quality)."""
        best = self.best()
        if best is None:
            return None
        floor = best.quality - tolerance
        contenders = [m for m in self.models if m.quality is not None and m.quality >= floor]
        priced = [m for m in contenders if m.cost_per_1k is not None]
        pool = priced or contenders
        return min(pool, key=lambda m: (_cost_key(m), -(m.quality or 0.0)))


@dataclass
class ReportOutput:
    run_id: str
    markdown_path: Path
    markdown: str
    chart_paths: list[Path]
    reports: list[SuiteReport]  # structured per-suite results, for an ASCII console summary


# -- aggregation (pure) ----------------------------------------------------------------------


def infer_scoring(detail: dict[str, Any]) -> str:
    """Scoring type from a cell's stored detail — decouples the report from the suite files."""
    if "dimensions" in detail:
        return "judge"
    if "schema_valid" in detail:
        return "structured"
    if "predicted" in detail:
        return "dedupe"
    return "unknown"


def aggregate(results: list[EvalResult]) -> list[SuiteReport]:
    """One :class:`SuiteReport` per suite, models sorted best-quality-first, frontier marked."""
    by_suite: dict[str, list[EvalResult]] = {}
    for result in results:
        by_suite.setdefault(result.suite, []).append(result)

    reports: list[SuiteReport] = []
    for suite in sorted(by_suite):
        rows = by_suite[suite]
        scoring = _suite_scoring(rows)
        label = _QUALITY_LABEL.get(scoring, "quality")
        scored = (_score_model(model, cells, scoring, label)
                  for model, cells in _by_model(rows).items())
        models = sorted(scored, key=lambda m: (m.quality is None, -(m.quality or 0.0), m.model))
        reports.append(
            SuiteReport(
                suite=suite,
                scoring=scoring,
                quality_label=label,
                models=models,
                frontier=pareto_frontier(models),
            )
        )
    return reports


def pareto_frontier(models: list[ModelScore]) -> set[str]:
    """Models not dominated on both axes (higher/equal quality *and* lower/equal cost)."""
    priced = [m for m in models if m.quality is not None and m.cost_per_1k is not None]
    frontier: set[str] = set()
    for candidate in priced:
        dominated = any(
            other is not candidate
            and other.quality >= candidate.quality
            and other.cost_per_1k <= candidate.cost_per_1k
            and (other.quality > candidate.quality or other.cost_per_1k < candidate.cost_per_1k)
            for other in priced
        )
        if not dominated:
            frontier.add(candidate.model)
    return frontier


def _by_model(rows: list[EvalResult]) -> dict[str, list[EvalResult]]:
    grouped: dict[str, list[EvalResult]] = {}
    for row in rows:
        grouped.setdefault(row.model, []).append(row)
    return grouped


def _suite_scoring(rows: list[EvalResult]) -> str:
    for row in rows:
        if row.status == "ok" and row.detail:
            return infer_scoring(row.detail)
    return "unknown"


def _score_model(model: str, cells: list[EvalResult], scoring: str, label: str) -> ModelScore:
    ok = [c for c in cells if c.status == "ok"]
    errors = sum(1 for c in cells if c.status == "error")
    skipped = sum(1 for c in cells if c.status == "skipped")
    quality, extra = _quality(scoring, ok)
    return ModelScore(
        model=model,
        n=len(ok),
        quality=quality,
        quality_label=label,
        cost_per_task=_mean(c.cost_usd for c in ok),
        latency_ms=_mean(c.latency_ms for c in ok),
        errors=errors,
        skipped=skipped,
        extra=extra,
    )


def _quality(scoring: str, ok: list[EvalResult]) -> tuple[float | None, dict[str, Any]]:
    if not ok:
        return None, {}
    if scoring == "dedupe":
        return _dedupe_quality(ok)
    if scoring == "structured":
        accuracy = _mean(c.score for c in ok)
        valid_rate = _mean(1.0 if c.detail.get("schema_valid") else 0.0 for c in ok)
        return accuracy, {"schema_valid_rate": valid_rate}
    if scoring == "judge":
        mean01 = _mean(c.score for c in ok)
        raw = _mean(c.detail.get("mean") for c in ok)
        return mean01, {"judge_mean_5": raw}
    return _mean(c.score for c in ok), {}


def _dedupe_quality(ok: list[EvalResult]) -> tuple[float, dict[str, Any]]:
    tp = fp = fn = 0
    for cell in ok:
        predicted = cell.detail.get("predicted")
        golden = cell.detail.get("golden")
        if predicted == "duplicate" and golden == "duplicate":
            tp += 1
        elif predicted == "duplicate":
            fp += 1
        elif golden == "duplicate":
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = _mean(c.score for c in ok)
    return f1, {"precision": precision, "recall": recall, "relation_accuracy": accuracy}


_QUALITY_LABEL = {
    "dedupe": "F1 (dup)",
    "structured": "field acc",
    "judge": "judge (0–1)",
}


def _mean(values: Any) -> float | None:
    collected = [v for v in values if v is not None]
    return sum(collected) / len(collected) if collected else None


def _cost_key(model: ModelScore) -> float:
    return model.cost_per_1k if model.cost_per_1k is not None else float("inf")


# -- rendering -------------------------------------------------------------------------------


def build_report(
    store: EvalStore,
    run_id: str | None = None,
    *,
    out_dir: Path,
    tolerance: float = DEFAULT_TOLERANCE,
) -> ReportOutput:
    """Aggregate a run, render its charts, and write ``report.md`` into ``out_dir``."""
    run_id = run_id or store.latest_run_id()
    if run_id is None:
        raise ValueError("no eval runs recorded yet — run a sweep first")
    run = next((r for r in store.runs() if r["run_id"] == run_id), None)
    results = store.results(run_id)
    if not results:
        raise ValueError(f"no results for run {run_id}")
    reports = aggregate(results)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chart_paths = [
        path
        for report in reports
        if (path := _render_scatter(report, out_dir)) is not None
    ]
    markdown = _render_markdown(run_id, run, reports, tolerance)
    markdown_path = out_dir / "report.md"
    markdown_path.write_text(markdown, encoding="utf-8")
    logger.info("wrote eval report: %s (%d charts)", markdown_path, len(chart_paths))
    return ReportOutput(run_id, markdown_path, markdown, chart_paths, reports)


def _render_markdown(
    run_id: str, run: dict[str, Any] | None, reports: list[SuiteReport], tolerance: float
) -> str:
    lines: list[str] = [f"# Eval price/performance matrix — `{run_id}`", ""]
    if run:
        lines += [
            f"- Run: {run['ts']}",
            f"- Suites: {', '.join(run['suites'])}",
            f"- Models: {', '.join(run['models'])}",
            f"- Samples/task: {run['samples_per_task']}"
            + ("  · **dry-run**" if run["dry_run"] else ""),
            "",
        ]

    lines += ["## Recommendation — which model should each agent job use?", ""]
    lines += _recommendation_table(reports, tolerance)
    lines += ["", f"_Recommended = cheapest model within {tolerance:.02f} of the best._", ""]

    for report in reports:
        lines += _suite_section(report)

    lines += _latency_section(reports)
    return "\n".join(lines).rstrip() + "\n"


def _recommendation_table(reports: list[SuiteReport], tolerance: float) -> list[str]:
    lines = [
        "| Agent job | Recommended model | Quality | Δ vs best | $/1k tasks |",
        "|---|---|---|---|---|",
    ]
    for report in reports:
        best = report.best()
        pick = report.recommended(tolerance)
        if pick is None or best is None:
            lines.append(f"| {_job(report.suite)} | _no scored cells_ |  |  |  |")
            continue
        delta = (best.quality or 0.0) - (pick.quality or 0.0)
        lines.append(
            f"| {_job(report.suite)} | `{pick.model}` | {_fmt_quality(pick)} "
            f"| {delta:+.03f} vs `{best.model}` | {_fmt_per_1k(pick)} |"
        )
    return lines


def _suite_section(report: SuiteReport) -> list[str]:
    lines = [f"## `{report.suite}` — {report.scoring}", ""]
    chart = f"chart-{report.suite}.png"
    lines += [f"![quality × cost for {report.suite}]({chart})", ""]
    header = ["model", report.quality_label, "extra", "$/1k", "latency ms", "n", "err", "pareto"]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for model in report.models:
        on_frontier = "●" if model.model in report.frontier else ""
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{model.model}`",
                    _fmt_quality(model),
                    _fmt_extra(report.scoring, model),
                    _fmt_per_1k(model),
                    _fmt_ms(model.latency_ms),
                    str(model.n),
                    str(model.errors) if model.errors else "",
                    on_frontier,
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def _latency_section(reports: list[SuiteReport]) -> list[str]:
    models = sorted({m.model for report in reports for m in report.models})
    if not models:
        return []
    header = "| model | " + " | ".join(r.suite for r in reports) + " |"
    lines = ["## Latency (mean ms per task)", "", header]
    lines.append("|---|" + "---|" * len(reports))
    latency = {
        (report.suite, model.model): model.latency_ms
        for report in reports
        for model in report.models
    }
    for model in models:
        cells = [_fmt_ms(latency.get((report.suite, model))) for report in reports]
        lines.append(f"| `{model}` | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _render_scatter(report: SuiteReport, out_dir: Path) -> Path | None:
    points = [m for m in report.models if m.quality is not None and m.cost_per_1k is not None]
    if not points:
        return None
    import matplotlib

    matplotlib.use("Agg")  # headless: render straight to PNG, never open a window
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    frontier_points = sorted(
        (m for m in points if m.model in report.frontier), key=lambda m: m.cost_per_1k
    )
    if len(frontier_points) > 1:
        ax.plot(
            [m.cost_per_1k for m in frontier_points],
            [m.quality for m in frontier_points],
            color="#999999", linewidth=1, linestyle="--", zorder=1, label="Pareto frontier",
        )
    for index, model in enumerate(points):
        on_frontier = model.model in report.frontier
        ax.scatter(
            model.cost_per_1k, model.quality,
            s=90 if on_frontier else 55,
            color=_OKABE_ITO[index % len(_OKABE_ITO)],
            edgecolors="black" if on_frontier else "none",
            linewidths=1.0, zorder=3,
        )
        ax.annotate(
            _short(model.model), (model.cost_per_1k, model.quality),
            textcoords="offset points", xytext=(6, 4), fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Cost — USD per 1,000 tasks (log scale)")
    ax.set_ylabel(f"Quality — {report.quality_label}")
    ax.set_title(f"{report.suite}: quality vs cost")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    if len(frontier_points) > 1:
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path = out_dir / f"chart-{report.suite}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# Okabe–Ito colorblind-safe qualitative palette (workspace dataviz convention: accessible, labeled).
_OKABE_ITO = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000",
)


def _job(suite: str) -> str:
    return _JOB_NAMES.get(suite, suite)


def _short(model: str) -> str:
    return model.split("/", 1)[-1]


def _fmt_quality(model: ModelScore) -> str:
    return "—" if model.quality is None else f"{model.quality:.3f}"


def _fmt_per_1k(model: ModelScore) -> str:
    return "—" if model.cost_per_1k is None else f"${model.cost_per_1k:.3f}"


def _fmt_ms(value: float | None) -> str:
    return "—" if value is None else f"{value:,.0f}"


def _fmt_extra(scoring: str, model: ModelScore) -> str:
    extra = model.extra
    if scoring == "dedupe" and "precision" in extra:
        return f"P {extra['precision']:.2f} / R {extra['recall']:.2f}"
    if scoring == "structured" and "schema_valid_rate" in extra:
        return f"valid {extra['schema_valid_rate']:.0%}"
    if scoring == "judge" and extra.get("judge_mean_5") is not None:
        return f"{extra['judge_mean_5']:.2f}/5"
    return ""
