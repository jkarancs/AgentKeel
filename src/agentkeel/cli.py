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
from agentkeel.mcp_client import MCPError, MCPToolset
from agentkeel.registry import TIERS, Registry
from agentkeel.telemetry import Meter

#: Passes selectable with --pass, mapped to the curator's internal pass names.
_PASS_ALIASES = {"dupes": "dupes", "links": "links", "tags": "tags"}
#: Preferred cheap-tier model for agents; falls back to the first cheap entry.
_PREFERRED_CHEAP = "google/gemini-2.5-flash-lite"

app = typer.Typer(
    help="OpenRouter client with a model registry and per-call cost telemetry.",
    no_args_is_help=True,
    add_completion=False,
)
keys_app = typer.Typer(help="Provider API keys (OS keyring, env-var fallback).",
                       no_args_is_help=True)
models_app = typer.Typer(help="Model registry: curated tiers over the /models catalog.",
                         no_args_is_help=True)
app.add_typer(keys_app, name="keys")
app.add_typer(models_app, name="models")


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
