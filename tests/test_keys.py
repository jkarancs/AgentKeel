"""Key storage: keyring service `agentkeel`, env-var fallback, masking."""

from __future__ import annotations

import keyring
import keyring.backends.fail
import pytest

from agentkeel import keys
from agentkeel.errors import ProviderError


class TestMask:
    def test_long_secret_masked(self) -> None:
        assert keys.mask("sk-or-v1-0123456789abcdef") == "sk-or-…cdef"

    def test_short_secret_fully_hidden(self) -> None:
        assert keys.mask("tiny") == "…"

    def test_empty_secret(self) -> None:
        assert keys.mask("") == ""


class TestKeyring:
    def test_set_get_delete_roundtrip(self) -> None:
        keys.set_key("openrouter", "sk-or-v1-test")
        assert keys.get_key("openrouter") == "sk-or-v1-test"
        assert keys.key_source("openrouter") == "keyring"
        keys.delete_key("openrouter")
        assert keys.get_key("openrouter") is None
        assert keys.key_source("openrouter") is None

    def test_stored_under_agentkeel_service(self, isolated_keyring) -> None:
        keys.set_key("openrouter", "sk-or-v1-test")
        assert isolated_keyring.get_password("agentkeel", "openrouter") == "sk-or-v1-test"


class TestEnvFallback:
    def test_env_var_name_from_provider(self) -> None:
        assert keys.env_var_name("openrouter") == "OPENROUTER_API_KEY"
        assert keys.env_var_name("my-proxy") == "MY_PROXY_API_KEY"

    def test_env_used_when_keyring_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-from-env")
        assert keys.get_key("openrouter") == "sk-or-v1-from-env"
        assert keys.key_source("openrouter") == "env"

    def test_keyring_wins_over_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-from-env")
        keys.set_key("openrouter", "sk-or-v1-from-keyring")
        assert keys.get_key("openrouter") == "sk-or-v1-from-keyring"

    def test_empty_env_var_means_no_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "")
        assert keys.get_key("openrouter") is None


class TestNoUsableBackend:
    def test_get_falls_back_to_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        keyring.set_keyring(keyring.backends.fail.Keyring())
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-ci")
        assert keys.get_key("openrouter") == "sk-or-v1-ci"
        assert keys.backend_name() == "none (env-var fallback only)"

    def test_set_raises_actionable_error(self) -> None:
        keyring.set_keyring(keyring.backends.fail.Keyring())
        with pytest.raises(ProviderError, match="OPENROUTER_API_KEY"):
            keys.set_key("openrouter", "sk-or-v1-test")
