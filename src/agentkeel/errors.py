"""Typed error hierarchy. Retry policy is encoded in the types.

:class:`RateLimitError`, :class:`ServerError`, and :class:`ProviderTimeoutError`
are retried with backoff by the client before surfacing; everything else fails
immediately. All messages are user-presentable.
"""

from __future__ import annotations


class ProviderError(Exception):
    """Base for provider failures with user-presentable messages."""


class MissingKeyError(ProviderError):
    """No API key available for the provider (keyring and env both empty)."""


class AuthError(ProviderError):
    """The provider rejected the API key (HTTP 401/403). Never retried."""


class RateLimitError(ProviderError):
    """HTTP 429 — retried with backoff before surfacing."""


class ServerError(ProviderError):
    """HTTP 5xx — retried with backoff before surfacing."""


class ProviderTimeoutError(ProviderError):
    """The request timed out — retried with backoff before surfacing."""


class StructuredOutputError(ProviderError):
    """The model's reply failed schema validation even after one repair attempt."""

    def __init__(self, message: str, *, raw_text: str, last_error: Exception) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.last_error = last_error
