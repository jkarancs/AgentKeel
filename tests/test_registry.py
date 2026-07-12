"""Registry: pricing normalization (per-token → $/Mtok), toml overlay, tiers, cache."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import FIXTURES

from agentkeel.errors import ProviderError
from agentkeel.registry import Registry, load_tier_aliases

MODELS_PAYLOAD = json.loads((FIXTURES / "models_response.json").read_text(encoding="utf-8"))


def refreshed_registry() -> Registry:
    registry = Registry()
    registry.refresh(lambda: MODELS_PAYLOAD)
    return registry


class TestPricingNormalization:
    def test_per_token_prices_become_usd_per_mtok(self) -> None:
        entry = refreshed_registry().get("deepseek/deepseek-v4-flash")
        assert entry is not None
        assert entry.usd_per_mtok_in == pytest.approx(0.09)
        assert entry.usd_per_mtok_out == pytest.approx(0.18)
        assert entry.context_window == 1048576

    def test_free_models_price_at_zero(self) -> None:
        entry = refreshed_registry().get("meta-llama/llama-3.3-70b-instruct:free")
        assert entry is not None
        assert entry.usd_per_mtok_in == 0.0
        assert entry.usd_per_mtok_out == 0.0

    def test_missing_pricing_stays_unknown(self) -> None:
        entry = refreshed_registry().get("mystery/no-pricing")
        assert entry is not None
        assert entry.usd_per_mtok_in is None
        assert entry.usd_per_mtok_out is None

    def test_capabilities_derived_from_supported_parameters(self) -> None:
        registry = refreshed_registry()
        rich = registry.get("deepseek/deepseek-v4-flash")
        bare = registry.get("meta-llama/llama-3.3-70b-instruct:free")
        assert rich is not None and bare is not None
        assert rich.supports("tools") and rich.supports("json") and rich.supports("streaming")
        assert bare.supports("streaming")
        assert not bare.supports("tools")


class TestCostMath:
    def test_cost_golden(self) -> None:
        entry = refreshed_registry().get("deepseek/deepseek-v4-flash")
        assert entry is not None
        # 1000 in @ $0.09/M + 500 out @ $0.18/M = 0.00009 + 0.00009
        assert entry.cost_usd(1000, 500) == pytest.approx(0.00018)

    def test_cost_unknown_without_usage_or_prices(self) -> None:
        registry = refreshed_registry()
        priced = registry.get("deepseek/deepseek-v4-flash")
        unpriced = registry.get("mystery/no-pricing")
        assert priced is not None and unpriced is not None
        assert priced.cost_usd(None, 500) is None
        assert unpriced.cost_usd(1000, 500) is None


class TestTomlOverlay:
    def test_tier_from_toml_overlays_cache_entry(self) -> None:
        entry = refreshed_registry().get("deepseek/deepseek-v4-flash")
        assert entry is not None
        assert entry.tier == "cheap"
        assert entry.usd_per_mtok_in is not None  # cache fields survive the overlay

    def test_curated_model_absent_from_cache_still_listed(self) -> None:
        entry = refreshed_registry().get("deepseek/deepseek-v4-pro")
        assert entry is not None
        assert entry.tier == "mid"
        assert entry.usd_per_mtok_in is None  # no cache data yet

    def test_by_tier_returns_only_curated(self) -> None:
        registry = refreshed_registry()
        cheap_ids = [entry.id for entry in registry.by_tier("cheap")]
        assert "deepseek/deepseek-v4-flash" in cheap_ids
        assert "mystery/no-pricing" not in cheap_ids

    def test_by_tier_rejects_unknown_tier(self) -> None:
        with pytest.raises(ValueError, match="unknown tier"):
            refreshed_registry().by_tier("luxury")  # type: ignore[arg-type]


class TestTierAliases:
    """P6 seam: aliases from AgentBosun's LiteLLM tier config resolve to catalog entries."""

    TIER_YAML = """\
model_list:
  - model_name: tier5
    litellm_params:
      model: openrouter/deepseek/deepseek-v4-flash
      api_key: os.environ/OPENROUTER_API_KEY
  - model_name: tier3
    litellm_params:
      model: openrouter/mystery/uncached-model
"""

    def tier_registry(self, tmp_path: Path) -> Registry:
        config = tmp_path / "tiers.yaml"
        config.write_text(self.TIER_YAML, encoding="utf-8")
        registry = Registry(tier_config=config)
        registry.refresh(lambda: MODELS_PAYLOAD)
        return registry

    def test_load_tier_aliases_strips_upstream_prefix(self, tmp_path: Path) -> None:
        config = tmp_path / "tiers.yaml"
        config.write_text(self.TIER_YAML, encoding="utf-8")
        assert load_tier_aliases(config) == {
            "tier5": "deepseek/deepseek-v4-flash",
            "tier3": "mystery/uncached-model",
        }

    def test_alias_prices_come_from_the_catalog(self, tmp_path: Path) -> None:
        entry = self.tier_registry(tmp_path).get("tier5")
        assert entry is not None
        assert entry.id == "tier5"
        assert entry.usd_per_mtok_in == pytest.approx(0.09)  # never duplicated in the yaml
        assert entry.cost_usd(1000, 500) == pytest.approx(0.00018)

    def test_alias_to_uncached_model_resolves_without_prices(self, tmp_path: Path) -> None:
        entry = self.tier_registry(tmp_path).get("tier3")
        assert entry is not None
        assert entry.usd_per_mtok_in is None

    def test_aliases_never_join_curated_tiers(self, tmp_path: Path) -> None:
        registry = self.tier_registry(tmp_path)
        assert registry.get("tier5") is not None
        for tier in ("cheap", "mid", "frontier"):
            assert all(not entry.id.startswith("tier") for entry in registry.by_tier(tier))

    def test_missing_tier_config_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ProviderError, match="no LiteLLM tier config"):
            load_tier_aliases(tmp_path / "nope.yaml")


class TestCache:
    def test_refresh_writes_versioned_cache(self, isolated_home: Path) -> None:
        registry = refreshed_registry()
        assert registry.cache_path == isolated_home / "models_cache.json"
        raw = json.loads(registry.cache_path.read_text(encoding="utf-8"))
        assert raw["version"] == 1
        assert len(raw["models"]) == 4
        assert registry.fetched_at is not None

    def test_fresh_instance_reads_cache_from_disk(self) -> None:
        refreshed_registry()
        entry = Registry().get("openai/gpt-5")
        assert entry is not None
        assert entry.usd_per_mtok_in == pytest.approx(1.25)
        assert entry.usd_per_mtok_out == pytest.approx(10.0)

    def test_unknown_cache_version_treated_as_absent(self) -> None:
        registry = refreshed_registry()
        registry.cache_path.write_text(
            json.dumps({"version": 999, "models": [{"id": "bogus"}]}), encoding="utf-8"
        )
        fresh = Registry()
        assert fresh.get("bogus") is None
        assert fresh.get("deepseek/deepseek-v4-pro") is not None  # curated toml entries remain

    def test_empty_refresh_raises_and_leaves_cache(self) -> None:
        registry = refreshed_registry()
        with pytest.raises(ProviderError, match="no models"):
            registry.refresh(lambda: {"data": []})
        assert Registry().get("openai/gpt-5") is not None  # old cache intact

    def test_before_first_refresh_only_curated_entries(self) -> None:
        registry = Registry()
        assert registry.fetched_at is None
        assert registry.get("mystery/no-pricing") is None
        assert registry.get("anthropic/claude-sonnet-5") is not None
