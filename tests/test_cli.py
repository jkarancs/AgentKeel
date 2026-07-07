"""CLI smoke tests via the typer runner: keys, models, costs."""

from __future__ import annotations

import json

import httpx
import respx
from conftest import FIXTURES
from typer.testing import CliRunner

from agentkeel.cli import app
from agentkeel.registry import Registry
from agentkeel.telemetry import Meter

runner = CliRunner()

MODELS_PAYLOAD = json.loads((FIXTURES / "models_response.json").read_text(encoding="utf-8"))


def _text(result) -> str:
    text = result.output
    try:
        text += result.stderr
    except (AttributeError, ValueError):
        pass  # stderr may be merged into output depending on runner version
    return text


class TestKeys:
    def test_status_when_unset_points_at_set_command(self) -> None:
        result = runner.invoke(app, ["keys", "status"])
        assert result.exit_code == 0
        assert "not set" in result.output
        assert "agentkeel keys set openrouter" in result.output

    def test_status_reports_env_source(self, monkeypatch) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-0123456789abcdef")
        result = runner.invoke(app, ["keys", "status"])
        assert "environment (OPENROUTER_API_KEY)" in result.output
        assert "sk-or-v1-0123456789abcdef" not in result.output  # only the mask is shown

    def test_set_stores_key_and_never_echoes_it(self, isolated_keyring) -> None:
        secret = "sk-or-v1-0123456789abcdef"
        result = runner.invoke(app, ["keys", "set", "openrouter"], input=f"{secret}\n")
        assert result.exit_code == 0
        assert isolated_keyring.get_password("agentkeel", "openrouter") == secret
        assert secret not in result.output
        assert "sk-or-…cdef" in result.output


class TestModels:
    def test_list_before_refresh_shows_curated_and_hints(self) -> None:
        result = runner.invoke(app, ["models", "list"])
        assert result.exit_code == 0
        assert "anthropic/claude-sonnet-4.5" in result.output
        assert "frontier" in result.output
        assert "models refresh" in result.output  # prices unknown hint

    @respx.mock
    def test_refresh_then_list_shows_prices(self) -> None:
        respx.get("https://openrouter.ai/api/v1/models").mock(
            return_value=httpx.Response(200, json=MODELS_PAYLOAD)
        )
        result = runner.invoke(app, ["models", "refresh"])
        assert result.exit_code == 0
        assert "cached 4 models" in result.output

        result = runner.invoke(app, ["models", "list", "--tier", "cheap"])
        assert result.exit_code == 0
        assert "google/gemini-2.5-flash-lite" in result.output
        assert "0.10" in result.output and "0.40" in result.output
        assert "openai/gpt-5 " not in result.output  # frontier model filtered out

    def test_list_all_includes_uncurated(self) -> None:
        Registry().refresh(lambda: MODELS_PAYLOAD)
        result = runner.invoke(app, ["models", "list", "--all"])
        assert "mystery/no-pricing" in result.output

    def test_unknown_tier_fails(self) -> None:
        result = runner.invoke(app, ["models", "list", "--tier", "luxury"])
        assert result.exit_code == 1
        assert "unknown tier" in _text(result)


class TestCosts:
    @staticmethod
    def _seed() -> None:
        meter = Meter()
        with meter.context(agent="vidsavant", task="summarize"):
            meter.record(model="a/one", kind="complete", status="ok", latency_ms=10,
                         prompt_tokens=100, completion_tokens=50, cost_usd=0.002,
                         provider_cost_usd=0.0021)
        with meter.context(agent="keel", task="chat"):
            meter.record(model="b/two", kind="complete", status="ok", latency_ms=10,
                         prompt_tokens=200, completion_tokens=10, cost_usd=0.001)

    def test_no_rows_message(self) -> None:
        result = runner.invoke(app, ["costs"])
        assert result.exit_code == 0
        assert "no calls recorded" in result.output

    def test_total_row(self) -> None:
        self._seed()
        result = runner.invoke(app, ["costs"])
        assert result.exit_code == 0
        assert "0.003000" in result.output
        assert "300" in result.output  # summed prompt tokens

    def test_group_by_agent_with_total(self) -> None:
        self._seed()
        result = runner.invoke(app, ["costs", "--by", "agent"])
        assert "vidsavant" in result.output
        assert "keel" in result.output
        assert "TOTAL" in result.output

    def test_since_window(self) -> None:
        self._seed()
        result = runner.invoke(app, ["costs", "--since", "7d"])
        assert result.exit_code == 0
        assert "0.003000" in result.output

    def test_bad_since_fails(self) -> None:
        result = runner.invoke(app, ["costs", "--since", "fortnight"])
        assert result.exit_code == 1
        assert "cannot parse --since" in _text(result)

    def test_bad_group_fails(self) -> None:
        self._seed()
        result = runner.invoke(app, ["costs", "--by", "user"])
        assert result.exit_code == 1
        assert "group by" in _text(result)
