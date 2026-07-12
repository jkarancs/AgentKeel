"""``agentkeel`` CLI: key management, model registry, and cost reports.

This is the only module that prints; the library itself only logs.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NoReturn

import typer

from agentkeel import keys
from agentkeel.agents.memory_curator import (
    PASS_NAMES,
    MemoryCurator,
    dedupe_precision_recall,
)
from agentkeel.client import Client
from agentkeel.errors import ProviderError
from agentkeel.evals import (
    EvalStore,
    SuiteError,
    build_report,
    estimate_sweep,
    load_all,
    sweep,
)
from agentkeel.evals.calibration import judge_human_agreement
from agentkeel.evals.generation import approx_tokens
from agentkeel.evals.pairwise import render_pairwise_markdown, run_pairwise_study
from agentkeel.evals.suite import Suite
from agentkeel.mcp_client import MCPError, MCPToolset
from agentkeel.registry import TIERS, Registry
from agentkeel.telemetry import Meter

#: Passes selectable with --pass, mapped to the curator's internal pass names.
_PASS_ALIASES = {"dupes": "dupes", "links": "links", "tags": "tags"}
#: Preferred cheap-tier model for agents; falls back to the first cheap entry.
_PREFERRED_CHEAP = "deepseek/deepseek-v4-flash"

app = typer.Typer(
    help="OpenRouter client with a model registry and per-call cost telemetry.",
    no_args_is_help=True,
    add_completion=False,
)
keys_app = typer.Typer(help="Provider API keys (OS keyring, env-var fallback).",
                       no_args_is_help=True)
models_app = typer.Typer(help="Model registry: curated tiers over the /models catalog.",
                         no_args_is_help=True)
evals_app = typer.Typer(
    help="Task suites, model sweeps, and the price/performance matrix.", no_args_is_help=True
)
app.add_typer(keys_app, name="keys")
app.add_typer(models_app, name="models")
app.add_typer(evals_app, name="evals")


@keys_app.command("set")
def keys_set(provider: str = typer.Argument("openrouter")) -> None:
    """Prompt for a key (hidden) and store it in the OS keyring."""
    secret = typer.prompt(f"{provider} API key", hide_input=True)
    try:
        keys.set_key(provider, secret)
    except ProviderError as exc:
        _fail(str(exc))
    typer.echo(f"stored {provider} key ({keys.mask(secret)}) via {keys.backend_name()}")


@keys_app.command("status")
def keys_status(provider: str = typer.Argument("openrouter")) -> None:
    """Show where the provider's key would come from."""
    source = keys.key_source(provider)
    secret = keys.get_key(provider)
    typer.echo(f"provider : {provider}")
    typer.echo(f"backend  : {keys.backend_name()}")
    if source == "env":
        typer.echo(f"source   : environment ({keys.env_var_name(provider)})")
    elif source == "keyring":
        typer.echo("source   : keyring")
    else:
        typer.echo(
            f"source   : not set — run `agentkeel keys set {provider}` "
            f"or export {keys.env_var_name(provider)}"
        )
    if secret:
        typer.echo(f"key      : {keys.mask(secret)}")


@models_app.command("refresh")
def models_refresh() -> None:
    """Pull the OpenRouter catalog (keyless) and cache normalized entries to disk."""
    registry = Registry()
    client = Client(registry=registry)
    try:
        count = registry.refresh(client.raw_models)
    except ProviderError as exc:
        _fail(str(exc))
    typer.echo(f"cached {count} models to {registry.cache_path}")


@models_app.command("list")
def models_list(
    tier: str | None = typer.Option(None, "--tier", help=f"one of: {', '.join(TIERS)}"),
    show_all: bool = typer.Option(
        False, "--all", help="include uncurated catalog models (no tier), not just models.toml"
    ),
) -> None:
    """Curated models by default; --all for the whole cached catalog."""
    registry = Registry()
    if tier is not None:
        if tier not in TIERS:
            _fail(f"unknown tier {tier!r} — expected one of: {', '.join(TIERS)}")
        entries = registry.by_tier(tier)  # type: ignore[arg-type]  # validated above
    elif show_all:
        entries = registry.all()
    else:
        entries = [entry for entry in registry.all() if entry.tier is not None]
    if not entries:
        _fail("no models to show — run `agentkeel models refresh` first")
    _print_table(
        ["id", "ctx", "$/Mtok in", "$/Mtok out", "tier"],
        [
            [
                entry.id,
                _fmt_int(entry.context_window),
                _fmt_price(entry.usd_per_mtok_in),
                _fmt_price(entry.usd_per_mtok_out),
                entry.tier or "-",
            ]
            for entry in entries
        ],
    )
    if registry.fetched_at is None:
        typer.echo("\nprices unknown — run `agentkeel models refresh` to pull the catalog")


@app.command()
def costs(
    since: str | None = typer.Option(
        None, "--since", help="window like 7d, 24h, 90m, or an ISO date (default: all time)"
    ),
    by: str | None = typer.Option(
        None, "--by", help="group by: model, agent, or task (default: one total row)"
    ),
) -> None:
    """Aggregate spend from the telemetry DB."""
    meter = Meter()
    try:
        rows = meter.aggregate(since=_parse_since(since), by=by)
    except ValueError as exc:
        _fail(str(exc))
    if not rows or all(row["calls"] == 0 for row in rows):
        typer.echo("no calls recorded" + (f" since {since}" if since else ""))
        return
    header = by or ""
    table = [
        [
            row["key"],
            _fmt_int(row["calls"]),
            _fmt_int(row["prompt_tokens"]),
            _fmt_int(row["completion_tokens"]),
            _fmt_cost(row["cost_usd"]),
            _fmt_cost(row["provider_cost_usd"]),
        ]
        for row in rows
    ]
    if by and len(rows) > 1:
        table.append(
            [
                "TOTAL",
                _fmt_int(sum(row["calls"] for row in rows)),
                _fmt_int(_sum_optional(rows, "prompt_tokens")),
                _fmt_int(_sum_optional(rows, "completion_tokens")),
                _fmt_cost(_sum_optional(rows, "cost_usd")),
                _fmt_cost(_sum_optional(rows, "provider_cost_usd")),
            ]
        )
    _print_table(
        [header, "calls", "prompt tok", "compl tok", "cost USD", "provider USD"], table
    )


@app.command("run")
def run_agent(
    agent: str = typer.Argument(..., help="Agent to run (currently: memory-curator)."),
    store: Path = typer.Option(..., "--store", help="Path to the MemoryHub content repo."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Report only — make no add_memory writes to the store."
    ),
    pass_: str | None = typer.Option(
        None, "--pass", help=f"Run one pass only: {', '.join(PASS_NAMES)} (default: all)."
    ),
    model: str | None = typer.Option(
        None, "--model", help="Override the model (default: a cheap-tier model)."
    ),
    server_cmd: str | None = typer.Option(
        None, "--server-cmd", help="Advanced: MCP server executable (default: the store's `hub`)."
    ),
    server_arg: list[str] = typer.Option(
        [], "--server-arg", help="Advanced: argument for --server-cmd (repeatable; default: mcp)."
    ),
) -> None:
    """Run a platform agent over a memory store (spends on the model — approve first).

    The memory curator finds near-duplicates, missing links, and tag drift, and emits its
    suggestions as private drafts and a dated report — it never edits active memories.
    """
    if agent != "memory-curator":
        _fail(f"unknown agent {agent!r} — the only agent in this phase is 'memory-curator'")
    if not store.exists():
        _fail(f"store path does not exist: {store}")
    passes = _parse_passes(pass_)

    registry = Registry()
    client = Client(registry=registry, meter=Meter())
    model_id = _cheap_model(registry, model)

    try:
        toolset = (
            MCPToolset(server_cmd, list(server_arg) or ["mcp"], cwd=store)
            if server_cmd
            else MCPToolset.for_memoryhub(store)
        )
    except MCPError as exc:
        _fail(str(exc))

    typer.echo(
        f"running {agent} over {store} with model {model_id}"
        + (" (dry-run)" if dry_run else "")
    )
    typer.echo("starting the memory server (first run warms its search index; ~30–60s)…")
    try:
        with toolset as tools:
            curator = MemoryCurator(
                client, tools, model=model_id, store=str(store), dry_run=dry_run
            )
            result = curator.curate(passes)
    except MCPError as exc:
        _fail(str(exc))
    except ProviderError as exc:
        _fail(str(exc))

    _print_curation_result(result)
    _maybe_print_dedupe_pr(store, result)


# -- evals ---------------------------------------------------------------------------------


@evals_app.command("list")
def evals_list() -> None:
    """List the discoverable eval suites (scoring type, task count, goldens awaiting review)."""
    suites = _load_suites("all")
    if not suites:
        _fail("no suites found — set AGENTKEEL_SUITES_DIR or check the packaged suites/ dir")
    _print_table(
        ["suite", "scoring", "tasks", "unapproved", "judge dims"],
        [
            [
                suite.name,
                suite.scoring,
                str(len(suite.tasks)),
                str(len(suite.unapproved)) if suite.unapproved else "-",
                ", ".join(suite.judge.dimensions) if suite.judge else "-",
            ]
            for suite in suites
        ],
    )
    for suite in suites:
        if suite.unapproved:
            typer.echo(
                f"  warning: {suite.name}: {len(suite.unapproved)} golden(s) awaiting human "
                "review before the numbers are trustworthy"
            )


@evals_app.command("estimate")
def evals_estimate(
    suite: str = typer.Option("all", "--suite", help="'all', or comma-separated suite names."),
    models: str = typer.Option(..., "--models", help="Comma-separated model ids to project."),
    samples: int = typer.Option(1, "--samples", help="Samples per task."),
) -> None:
    """Project sweep cost from token estimates — the number a human approves before spending."""
    suites = _load_suites(suite)
    model_ids = _parse_models(models)
    estimate = estimate_sweep(suites, model_ids, Registry(), samples_per_task=samples)
    _print_table(
        ["model", "cells", "prompt tok", "compl tok", "gen $", "judge $", "total $"],
        [
            [
                row.model,
                _fmt_int(row.cells),
                _fmt_int(row.prompt_tokens),
                _fmt_int(row.completion_tokens),
                _fmt_cost(row.generation_cost_usd),
                _fmt_cost(row.judge_cost_usd) if row.judge_cost_usd else "-",
                _fmt_cost(row.total_cost_usd) if row.priced else "?",
            ]
            for row in estimate.per_model
        ],
    )
    typer.echo(
        f"\nprojected total: ${estimate.total_cost_usd:.4f} over {estimate.total_cells} cells "
        f"({samples} sample(s)/task)"
    )
    if estimate.unpriced_models:
        typer.echo(
            "  warning: no registry price for: "
            + ", ".join(estimate.unpriced_models)
            + " — run `agentkeel models refresh` (their cost is excluded from the total)"
        )
    if estimate.unpriced_judges:
        typer.echo(
            "  warning: no registry price for judge(s): " + ", ".join(estimate.unpriced_judges)
        )


@evals_app.command("run")
def evals_run(
    suite: str = typer.Option("all", "--suite", help="'all', or comma-separated suite names."),
    models: str | None = typer.Option(
        None, "--models", help="Comma-separated model ids (required unless --dry-run)."
    ),
    samples: int = typer.Option(1, "--samples", help="Samples per task."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Validate the pipeline: 2 cheap models x 3 tasks/suite."
    ),
    resume: str | None = typer.Option(
        None, "--resume", help="Resume a run_id, skipping cells already scored."
    ),
    yes: bool = typer.Option(False, "--yes", help="Skip the paid-sweep confirmation prompt."),
) -> None:
    """Sweep models over suites (generate, score, persist). Prints projected cost first."""
    suites = _load_suites(suite)
    registry = Registry()
    if dry_run:
        model_ids = _parse_models(models) if models else _two_cheap_models(registry)
        max_tasks: int | None = 3
    else:
        if not models:
            _fail("--models is required for a real sweep (or use --dry-run)")
        model_ids = _parse_models(models)
        max_tasks = None

    estimate = estimate_sweep(suites, model_ids, registry, samples_per_task=samples)
    typer.echo(
        f"sweep: {len(suites)} suite(s) x {len(model_ids)} model(s), "
        f"projected ${estimate.total_cost_usd:.4f}"
        + ("  (dry-run)" if dry_run else "")
    )
    if not dry_run and not yes:
        typer.confirm("proceed with the paid sweep?", abort=True)

    client = Client(registry=registry, meter=Meter())
    store = EvalStore()
    try:
        summary = sweep(
            suites,
            model_ids,
            client=client,
            store=store,
            registry=registry,
            samples_per_task=samples,
            run_id=resume,
            dry_run=dry_run,
            max_tasks_per_suite=max_tasks,
            progress=lambda message: typer.echo(f"  {message}"),
        )
    except ProviderError as exc:
        _fail(str(exc))
    typer.echo(
        f"\nrun {summary.run_id}: {summary.scored} scored, "
        f"{summary.skipped_existing} already done, "
        f"{summary.skipped_self_judge} skipped (self-judge), {summary.errored} errored"
    )
    typer.echo(f"next: agentkeel evals report --run-id {summary.run_id}")


@evals_app.command("report")
def evals_report(
    run_id: str | None = typer.Option(None, "--run-id", help="Defaults to the latest run."),
    out: Path = typer.Option(
        Path("eval-report"), "--out", help="Directory for report.md + chart PNGs."
    ),
) -> None:
    """Build the quality x cost x latency matrix + recommendation table for a run."""
    store = EvalStore()
    try:
        output = build_report(store, run_id, out_dir=out)
    except ValueError as exc:
        _fail(str(exc))
    typer.echo(f"wrote {output.markdown_path} ({len(output.chart_paths)} chart(s))")
    typer.echo("\nRecommendation (which model should each agent job use?):")
    rows = []
    for suite_report in output.reports:
        best = suite_report.best()
        pick = suite_report.recommended()
        if pick is None or best is None:
            rows.append([suite_report.suite, "(no scored cells)", "-", "-", "-"])
            continue
        delta = (best.quality or 0.0) - (pick.quality or 0.0)
        per_1k = "-" if pick.cost_per_1k is None else f"${pick.cost_per_1k:.3f}"
        quality = "-" if pick.quality is None else f"{pick.quality:.3f}"
        rows.append([suite_report.suite, pick.model, quality, f"{delta:+.3f}", per_1k])
    _print_table(["agent job", "recommended model", "quality", "delta", "$/1k tasks"], rows)


@evals_app.command("calibrate")
def evals_calibrate(
    labels: Path = typer.Option(
        ..., "--labels", help="JSON of human blind scores: {human:[{task_id,model,score}]}."
    ),
    run_id: str | None = typer.Option(None, "--run-id", help="Run to pull judge scores from."),
    threshold: float | None = typer.Option(
        None, "--threshold", help="1-5 pass/fail cutoff for kappa (overrides the labels file)."
    ),
) -> None:
    """Report judge-human agreement (Cohen's kappa + Spearman rho). Gate the sweep on kappa>=0.4."""
    if not labels.exists():
        _fail(f"labels file not found: {labels}")
    spec = json.loads(labels.read_text(encoding="utf-8"))
    # An explicit --threshold wins; otherwise fall back to the labels file, then 3.5.
    cutoff = float(threshold if threshold is not None else spec.get("threshold", 3.5))
    judge_scores, human_scores, missing = _collect_calibration(EvalStore(), run_id, spec)
    if not judge_scores:
        _fail("no judge scores matched the human labels — check --run-id and task_id/model keys")
    agreement = judge_human_agreement(judge_scores, human_scores, threshold=cutoff)
    typer.echo(f"paired outputs : {agreement.n}" + (f"  ({missing} unmatched)" if missing else ""))
    typer.echo(f"pass threshold : score >= {cutoff:g} (of 5)")
    typer.echo(f"raw agreement  : {agreement.raw_agreement:.0%}")
    typer.echo(f"Cohen's kappa  : {agreement.kappa:.3f}")
    typer.echo(f"Spearman rho   : {agreement.spearman:.3f}")
    typer.echo(
        "confusion      : both-pass "
        f"{agreement.both_pass}, both-fail {agreement.both_fail}, "
        f"judge-only-pass {agreement.judge_pass_human_fail}, "
        f"human-only-pass {agreement.judge_fail_human_pass}"
    )
    verdict = "TRUST" if agreement.kappa >= 0.4 else "ITERATE THE RUBRIC"
    decision = "yes" if agreement.kappa >= 0.4 else "no"
    typer.echo(f"\nkappa >= 0.4? {decision} -> {verdict}")


@evals_app.command("pairwise")
def evals_pairwise(
    suite: str = typer.Option(..., "--suite", help="Judge suite whose summaries to compare."),
    judges: str = typer.Option(
        ..., "--judges", help="Comma-separated judge model ids (>=2 for inter-judge agreement)."
    ),
    run_id: str | None = typer.Option(None, "--run-id", help="Sweep run to reuse (else latest)."),
    models: str | None = typer.Option(None, "--models", help="Subset of models (default: all)."),
    exclude_task: list[str] = typer.Option(
        [], "--exclude-task", help="Task id to skip, e.g. a very long transcript (repeatable)."
    ),
    out: Path = typer.Option(Path("eval-report"), "--out", help="Directory for the report."),
    yes: bool = typer.Option(False, "--yes", help="Skip the cost confirmation prompt."),
) -> None:
    """Rank a suite's models by pairwise A-vs-B judging (reuses a sweep's summaries; no regen).

    Runs each pair in both display orders (cancels position bias) with each judge, then reports
    per-judge Bradley-Terry rankings and inter-judge agreement -- a human-free trust signal.
    """
    registry = Registry()
    store = EvalStore()
    run = run_id or store.latest_run_id()
    if run is None:
        _fail("no eval runs recorded yet -- run a sweep first")
    the_suite = _load_suites(suite)[0]
    results = [
        r for r in store.results(run)
        if r.suite == suite and r.status == "ok" and (r.output or "").strip()
    ]
    if not results:
        _fail(f"no scored summaries for suite {suite!r} in run {run}")
    outputs = {(r.task_id, r.model): r.output or "" for r in results}
    model_ids = _parse_models(models) if models else sorted({r.model for r in results})
    if len(model_ids) < 2:
        _fail("pairwise needs at least 2 models to compare")
    judge_ids = [j.strip() for j in judges.split(",") if j.strip()]
    if not judge_ids:
        _fail("pass --judges model-a,model-b")
    task_input = {t.id: t.input for t in the_suite.tasks}
    task_ids = sorted({t for (t, _m) in outputs if t in task_input} - set(exclude_task))

    projected = _pairwise_cost(the_suite, outputs, model_ids, judge_ids, task_ids, registry)
    n_calls = len(task_ids) * len(model_ids) * (len(model_ids) - 1) // 2 * 2 * len(judge_ids)
    typer.echo(
        f"pairwise: {len(task_ids)} task(s) x {len(model_ids)} models x {len(judge_ids)} judge(s) "
        f"= {n_calls} calls, projected ${projected:.4f}"
    )
    if not yes:
        typer.confirm("proceed with the paid pairwise study?", abort=True)

    client = Client(registry=registry, meter=Meter())
    study = run_pairwise_study(
        client, suite=the_suite, outputs=outputs, models=model_ids, judges=judge_ids,
        run_id=run, exclude_tasks=tuple(exclude_task),
        progress=lambda message: typer.echo(f"  {message}"),
    )
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / f"pairwise-{suite}.md"
    report_path.write_text(render_pairwise_markdown(study), encoding="utf-8")
    typer.echo(f"\nwrote {report_path}")
    typer.echo("\nconsensus ranking (mean Bradley-Terry strength):")
    _print_table(
        ["#", "model"],
        [[str(i), m] for i, m in enumerate(study.consensus_ranking(), 1)],
    )
    for judge_a, judge_b, agree in study.agreements:
        typer.echo(
            f"agreement {judge_a} vs {judge_b}: "
            f"verdict {agree['verdict_agreement']:.0%}, "
            f"non-contradiction {agree['non_contradiction']:.0%}, "
            f"ranking rho {agree['ranking_spearman']:+.2f}"
        )


def _pairwise_cost(suite, outputs, models, judges, task_ids, registry: Registry) -> float:  # noqa: ANN001
    """Projected pairwise cost: each pair judged in both orders by each judge."""
    total = 0.0
    n_pairs = len(models) * (len(models) - 1) // 2
    task_in = {t.id: t.input for t in suite.tasks}
    for judge in judges:
        entry = registry.get(judge)
        if entry is None:
            continue
        for task_id in task_ids:
            summ_tokens = sum(
                approx_tokens(outputs.get((task_id, m), "")) for m in models
            ) / max(len(models), 1) * 2  # ~two summaries per comparison
            per_call_in = approx_tokens(task_in.get(task_id, "")) + summ_tokens + 250
            calls = n_pairs * 2  # both orders
            cost = entry.cost_usd(int(per_call_in), 100)
            total += (cost or 0.0) * calls
    return total


def _load_suites(suite: str) -> list[Suite]:
    try:
        names = (
            None if suite.strip() == "all"
            else [s.strip() for s in suite.split(",") if s.strip()]
        )
        return load_all(names=names)
    except SuiteError as exc:
        _fail(str(exc))


def _parse_models(models: str | None) -> list[str]:
    ids = [model.strip() for model in (models or "").split(",") if model.strip()]
    if not ids:
        _fail("no models given — pass --models model-a,model-b")
    return ids


def _two_cheap_models(registry: Registry) -> list[str]:
    cheap = [entry.id for entry in registry.by_tier("cheap")]
    if not cheap:
        _fail("no cheap-tier models — run `agentkeel models refresh` or pass --models")
    return cheap[:2]


def _collect_calibration(
    store: EvalStore, run_id: str | None, spec: dict
) -> tuple[list[float], list[float], int]:
    """Pair each human label with the judge's stored mean score for the same cell."""
    run_id = run_id or store.latest_run_id()
    results = store.results(run_id) if run_id else []
    judge_mean = {
        (row.suite, row.task_id, row.model): row.detail.get("mean")
        for row in results
        if row.status == "ok" and "dimensions" in row.detail
    }
    suite = spec.get("suite")
    judge_scores: list[float] = []
    human_scores: list[float] = []
    missing = 0
    for label in spec.get("human", []):
        key = (label.get("suite", suite), label["task_id"], label["model"])
        mean = judge_mean.get(key)
        if mean is None:
            missing += 1
            continue
        judge_scores.append(float(mean))
        human_scores.append(float(label["score"]))
    return judge_scores, human_scores, missing


def _parse_passes(pass_: str | None) -> set[str] | None:
    if pass_ is None:
        return None
    key = pass_.strip().lower()
    if key not in _PASS_ALIASES:
        _fail(f"unknown --pass {pass_!r} — expected one of: {', '.join(PASS_NAMES)}")
    return {_PASS_ALIASES[key]}


def _cheap_model(registry: Registry, override: str | None) -> str:
    if override:
        return override
    cheap = registry.by_tier("cheap")
    if not cheap:
        _fail(
            "no cheap-tier model in the registry — run `agentkeel models refresh` "
            "or pass --model"
        )
    ids = [entry.id for entry in cheap]
    return _PREFERRED_CHEAP if _PREFERRED_CHEAP in ids else ids[0]


def _print_curation_result(result) -> None:  # noqa: ANN001 — CurationResult, avoid import cycle noise
    typer.echo("")
    for key, value in result.counts.items():
        typer.echo(f"  {key.replace('_', ' '):18s}: {value}")
    if result.drafts_created:
        typer.echo("  drafts: " + ", ".join(result.drafts_created))
    if result.report_path is not None:
        typer.echo(f"\nreport: {result.report_path}")
    typer.echo(f"transcript: run {result.run_id}")
    if result.dry_run:
        typer.echo("(dry-run: no drafts written)")


def _maybe_print_dedupe_pr(store: Path, result) -> None:  # noqa: ANN001
    labels_path = store / "labels.json"
    if not labels_path.exists() or "dupes" not in result.passes:
        return
    try:
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    scores = dedupe_precision_recall(result.duplicates, labels)
    typer.echo(
        f"\ndedupe vs labels: precision {scores['precision']:.2f}, recall {scores['recall']:.2f} "
        f"(tp={scores['tp']}, fp={scores['fp']}, fn={scores['fn']})"
    )


def _sum_optional(rows: list[dict], key: str) -> float | int | None:
    values = [row[key] for row in rows if row[key] is not None]
    return sum(values) if values else None


def _parse_since(value: str | None) -> datetime | None:
    if value is None:
        return None
    match = re.fullmatch(r"(\d+)([dhm])", value.strip().lower())
    if match:
        amount = int(match.group(1))
        unit = {"d": "days", "h": "hours", "m": "minutes"}[match.group(2)]
        return datetime.now(UTC) - timedelta(**{unit: amount})
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        _fail(f"cannot parse --since {value!r} — use 7d, 24h, 90m, or an ISO date")
    return parsed.astimezone() if parsed.tzinfo is None else parsed


def _fmt_int(value: int | float | None) -> str:
    return f"{int(value):,}" if value is not None else "-"


def _fmt_price(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "-"


def _fmt_cost(value: float | None) -> str:
    return f"{value:.6f}" if value is not None else "-"


def _print_table(headers: list[str], rows: list[list[str]]) -> None:
    """Plain aligned columns: first column left, the rest right."""
    widths = [
        max(len(headers[column]), *(len(row[column]) for row in rows))
        for column in range(len(headers))
    ]

    def render(cells: list[str]) -> str:
        first = cells[0].ljust(widths[0])
        rest = (cell.rjust(width) for cell, width in zip(cells[1:], widths[1:], strict=True))
        return "  ".join([first, *rest]).rstrip()

    typer.echo(render(headers))
    typer.echo("  ".join("-" * width for width in widths))
    for row in rows:
        typer.echo(render(row))


def _fail(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(code=1)
