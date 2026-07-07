"""API-key lookup: OS keyring (service ``agentkeel``) with an env-var fallback.

Agents and CI boxes usually have no keyring backend, so ``get_key`` falls back
to ``<PROVIDER>_API_KEY`` (e.g. ``OPENROUTER_API_KEY``). Writes go to the
keyring only — there is deliberately no encrypted-file store here; ephemeral
environments should use the env var. Secrets must never be logged or persisted
by this library.
"""

from __future__ import annotations

import logging
import os

import keyring
import keyring.backends.fail
from keyring.errors import KeyringError

from agentkeel.errors import ProviderError

logger = logging.getLogger(__name__)

SERVICE_NAME = "agentkeel"


def mask(secret: str) -> str:
    """``sk-or-v1-…1234f3a2`` → ``sk-or-…f3a2``; short secrets stay fully hidden."""
    if not secret:
        return ""
    if len(secret) <= 10:
        return "…"
    return f"{secret[:6]}…{secret[-4:]}"


def env_var_name(provider: str) -> str:
    return f"{provider.upper().replace('-', '_')}_API_KEY"


def backend_name() -> str:
    """Human-readable name of the active keyring backend (for ``keys status``)."""
    if _keyring_usable():
        kr = keyring.get_keyring()
        return f"{type(kr).__module__}.{type(kr).__name__}"
    return "none (env-var fallback only)"


def set_key(provider: str, secret: str) -> None:
    if not _keyring_usable():
        raise ProviderError(
            "no usable OS keyring backend — set the "
            f"{env_var_name(provider)} environment variable instead"
        )
    keyring.set_password(SERVICE_NAME, provider, secret)


def get_key(provider: str) -> str | None:
    if _keyring_usable():
        try:
            secret = keyring.get_password(SERVICE_NAME, provider)
            if secret is not None:
                return secret
        except KeyringError:
            logger.warning("keyring read failed; falling back to the environment")
    return os.environ.get(env_var_name(provider)) or None


def key_source(provider: str) -> str | None:
    """Where ``get_key`` would find the key: ``"keyring"``, ``"env"``, or ``None``."""
    if _keyring_usable():
        try:
            if keyring.get_password(SERVICE_NAME, provider) is not None:
                return "keyring"
        except KeyringError:
            pass
    if os.environ.get(env_var_name(provider)):
        return "env"
    return None


def delete_key(provider: str) -> None:
    if not _keyring_usable():
        return
    try:
        keyring.delete_password(SERVICE_NAME, provider)
    except KeyringError:
        pass  # nothing stored


def _keyring_usable() -> bool:
    return not isinstance(keyring.get_keyring(), keyring.backends.fail.Keyring)
