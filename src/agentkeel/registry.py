"""Model registry: catalog entries with pricing, capabilities, and a quality tier.

Two layers merge into the registry:

1. A disk cache of OpenRouter's ``GET /models`` catalog, written by
   :meth:`Registry.refresh` (OpenRouter prices are USD **per token**; we
   normalize to USD per million tokens at refresh time).
2. Curated overrides in the committed ``models.toml`` package file — tier
   assignments and any hand-pinned fields. Toml wins over the cache.

Tiers are hand-assigned (``cheap``/``mid``/``frontier``); the API has no such
notion, so ``by_tier`` only ever returns curated models.

A third, optional layer serves AgentBosun (P6): ``tier_config`` points at a LiteLLM
router config (AgentBosun's ``config/tiers.yaml`` — the tier registry of record), whose
``tier1..tier5`` aliases become resolvable entries priced from the cached catalog. Prices
are never duplicated into that file; the alias entry *is* the underlying model's entry.
"""

from __future__ import annotations

import json
import logging
import tomllib
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from agentkeel.errors import ProviderError
from agentkeel.paths import agentkeel_home

logger = logging.getLogger(__name__)

Tier = Literal["cheap", "mid", "frontier"]
TIERS: tuple[Tier, ...] = ("cheap", "mid", "frontier")

_CACHE_VERSION = 1


class ModelEntry(BaseModel):
    id: str
    name: str | None = None
    context_window: int | None = None
    usd_per_mtok_in: float | None = None
    usd_per_mtok_out: float | None = None
    capabilities: list[str] = []  # subset of: tools, json, streaming
    tier: Tier | None = None
    #: Self-hosted seam (P7/P9): when set, the eval runner routes this model's calls to a client
    #: at this endpoint (with ``provider`` for its key/env) instead of the default OpenRouter one.
    base_url: str | None = None
    provider: str | None = None

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    def cost_usd(self, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
        """Cost of one call at this entry's prices; None when prices or usage are unknown."""
        if (
            self.usd_per_mtok_in is None
            or self.usd_per_mtok_out is None
            or prompt_tokens is None
            or completion_tokens is None
        ):
            return None
        return (
            prompt_tokens * self.usd_per_mtok_in + completion_tokens * self.usd_per_mtok_out
        ) / 1_000_000


class Registry:
    def __init__(
        self,
        cache_path: str | Path | None = None,
        *,
        tier_config: str | Path | None = None,
    ) -> None:
        self.cache_path = (
            Path(cache_path) if cache_path is not None else agentkeel_home() / "models_cache.json"
        )
        self.tier_config = Path(tier_config) if tier_config is not None else None
        self._entries: dict[str, ModelEntry] | None = None

    # -- lookups -----------------------------------------------------------------

    def get(self, model_id: str) -> ModelEntry | None:
        return self._load().get(model_id)

    def by_tier(self, tier: Tier) -> list[ModelEntry]:
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier!r} — expected one of {', '.join(TIERS)}")
        return [entry for entry in self.all() if entry.tier == tier]

    def all(self) -> list[ModelEntry]:
        return sorted(self._load().values(), key=lambda entry: entry.id)

    @property
    def fetched_at(self) -> datetime | None:
        """When the cache was last refreshed; None before the first refresh."""
        raw = self._read_cache()
        if raw is None:
            return None
        return datetime.fromisoformat(raw["fetched_at"])

    # -- refresh -----------------------------------------------------------------

    def refresh(self, fetch: Callable[[], dict[str, Any]]) -> int:
        """Rebuild the cache from a ``GET /models`` payload (``Client.raw_models``)."""
        payload = fetch()
        items = payload.get("data") or []
        entries = [_entry_from_api(item) for item in items if item.get("id")]
        if not entries:
            raise ProviderError("model catalog refresh returned no models — cache left untouched")
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(
                {
                    "version": _CACHE_VERSION,
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "models": [entry.model_dump() for entry in entries],
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        self._entries = None
        return len(entries)

    # -- internals -----------------------------------------------------------------

    def _load(self) -> dict[str, ModelEntry]:
        if self._entries is None:
            entries: dict[str, ModelEntry] = {}
            raw = self._read_cache()
            if raw is not None:
                for item in raw["models"]:
                    entry = ModelEntry.model_validate(item)
                    entries[entry.id] = entry
            for model_id, overrides in _toml_overrides().items():
                base = entries.get(model_id) or ModelEntry(id=model_id)
                entries[model_id] = base.model_copy(update=overrides)
            if self.tier_config is not None:
                for alias, target in load_tier_aliases(self.tier_config).items():
                    base = entries.get(target)
                    if base is None:
                        logger.debug("tier alias %s -> %s: not in the catalog cache", alias, target)
                        base = ModelEntry(id=target)
                    # Alias entries answer lookups/pricing but never join a hand-curated tier
                    # (they would duplicate their underlying model in by_tier results).
                    entries[alias] = base.model_copy(
                        update={"id": alias, "name": f"{alias} -> {target}", "tier": None}
                    )
            self._entries = entries
        return self._entries

    def _read_cache(self) -> dict[str, Any] | None:
        if not self.cache_path.exists():
            return None
        raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        if raw.get("version") != _CACHE_VERSION:
            return None  # stale format — treat as absent; a refresh rewrites it
        return raw


def _entry_from_api(item: dict[str, Any]) -> ModelEntry:
    pricing = item.get("pricing") or {}
    per_token_in = _as_float(pricing.get("prompt"))
    per_token_out = _as_float(pricing.get("completion"))
    supported = item.get("supported_parameters") or []
    capabilities = ["streaming"]
    if "tools" in supported:
        capabilities.append("tools")
    if "response_format" in supported or "structured_outputs" in supported:
        capabilities.append("json")
    return ModelEntry(
        id=item["id"],
        name=item.get("name"),
        context_window=item.get("context_length"),
        usd_per_mtok_in=per_token_in * 1_000_000 if per_token_in is not None else None,
        usd_per_mtok_out=per_token_out * 1_000_000 if per_token_out is not None else None,
        capabilities=capabilities,
    )


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _toml_overrides() -> dict[str, dict[str, Any]]:
    text = files("agentkeel").joinpath("models.toml").read_text(encoding="utf-8")
    return tomllib.loads(text).get("models", {})


def load_tier_aliases(config_path: str | Path) -> dict[str, str]:
    """``{alias: catalog model id}`` from a LiteLLM router config's ``model_list``.

    The one upstream is OpenRouter (AgentBosun merge amendment 1), so the route prefix
    ``openrouter/`` is stripped to recover the catalog id this registry prices. Semantic
    validation of the file (alias scheme, vendors, roles) is AgentBosun's job — here a
    malformed file just yields no aliases for its broken entries.
    """
    path = Path(config_path)
    if not path.is_file():
        raise ProviderError(f"no LiteLLM tier config at {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ProviderError(f"{path}: invalid YAML — {exc}") from exc
    aliases: dict[str, str] = {}
    for item in raw.get("model_list") or []:
        if not isinstance(item, dict):
            continue
        alias = item.get("model_name")
        route = (item.get("litellm_params") or {}).get("model")
        if isinstance(alias, str) and isinstance(route, str):
            aliases[alias] = route.removeprefix("openrouter/")
    return aliases
