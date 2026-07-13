"""httpx client for OpenRouter and any OpenAI chat-completions-compatible API.

Extracted from VidSavant's provider layer. Transient failures (429, 5xx,
timeouts) are retried with exponential backoff via tenacity; auth failures
surface immediately as :class:`AuthError`. Every ``complete``/``stream`` call —
including failures — lands one telemetry row in the client's :class:`Meter`,
costed from :class:`Registry` prices when the model is known.

OpenRouter quirks handled here: SSE comment lines (``: OPENROUTER PROCESSING``),
error payloads that are dicts or bare strings, per-token pricing, and the native
``usage.cost`` field (requested via ``usage: {"include": true}``, recorded as
``provider_cost_usd`` for reconciliation).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from agentkeel import keys
from agentkeel.errors import (
    AuthError,
    MissingKeyError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
    StructuredOutputError,
)
from agentkeel.registry import Registry
from agentkeel.telemetry import Meter
from agentkeel.types import Completion, Message, ModelInfo, ToolCall

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"

_RETRYABLE = (RateLimitError, ServerError, ProviderTimeoutError)

_REPAIR_PROMPT = (
    "Your previous reply was not valid JSON for the required schema. "
    "Validation error:\n{error}\n\n"
    "Reply again with ONLY the corrected JSON object — no prose, no code fences."
)


class Client:
    """One provider endpoint + key + telemetry sink.

    With no arguments this is an OpenRouter client whose key comes from the OS
    keyring (service ``agentkeel``) or ``OPENROUTER_API_KEY``, metering to the
    default telemetry DB.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        provider: str = "openrouter",
        base_url: str = DEFAULT_BASE_URL,
        extra_headers: dict[str, str] | None = None,
        timeout_s: float = 120.0,
        max_attempts: int = 3,
        backoff_base_s: float = 0.5,
        meter: Meter | None = None,
        registry: Registry | None = None,
        request_usage_accounting: bool = True,
        key_hint: str | None = None,
    ) -> None:
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key if api_key is not None else keys.get_key(provider)
        self.extra_headers = {"X-Title": "AgentKeel"} | (extra_headers or {})
        # Embedding apps override this so key errors point at *their* remediation
        # command (e.g. "vidsavant keys set openrouter") instead of agentkeel's.
        self.key_hint = key_hint or f"agentkeel keys set {provider}"
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self.backoff_base_s = backoff_base_s
        self.meter = meter if meter is not None else Meter()
        self.registry = registry if registry is not None else Registry()
        self.request_usage_accounting = request_usage_accounting

    # -- completions ---------------------------------------------------------------

    def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> Completion:
        """One chat completion. ``tools``/``tool_choice`` take OpenAI wire format;
        requested tool invocations come back as ``Completion.tool_calls``."""
        started = time.perf_counter()
        try:
            self._require_key()
            payload = self._chat_payload(
                messages,
                model,
                max_tokens,
                temperature,
                tools=tools,
                tool_choice=tool_choice,
                response_format=response_format,
            )
            data = self._request_with_retry("POST", "/chat/completions", payload)
            completion = self._parse_completion(data, requested_model=model)
        except Exception as exc:
            self.meter.record(
                model=model,
                kind="complete",
                status="error",
                latency_ms=_elapsed_ms(started),
                error=_error_text(exc),
            )
            raise
        usage = data.get("usage") or {}
        self.meter.record(
            model=completion.model or model,
            kind="complete",
            status="ok",
            latency_ms=_elapsed_ms(started),
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            cached_tokens=completion.cached_prompt_tokens,
            cache_write_tokens=completion.cache_write_tokens,
            cost_usd=self._registry_cost(
                completion.model or model, completion.prompt_tokens, completion.completion_tokens
            ),
            provider_cost_usd=_usage_cost(usage),
        )
        return completion

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        """Yield content deltas from an SSE stream. No retry — callers restart.

        The telemetry row lands when the stream ends (ok, error, or cancelled);
        token counts and native cost come from the final usage chunk when
        OpenRouter sends one.
        """
        started = time.perf_counter()
        ttft_ms: float | None = None
        usage: dict[str, Any] = {}
        served_model: str | None = None
        status = "ok"
        error: str | None = None
        try:
            self._require_key()
            payload = self._chat_payload(messages, model, max_tokens, temperature)
            payload["stream"] = True
            async with httpx.AsyncClient(timeout=self.timeout_s) as http:
                async with http.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=self._headers(),
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        self._raise_for_status(response)
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue  # SSE comments (": OPENROUTER PROCESSING") and blanks
                        data = line[len("data:") :].strip()
                        if data == "[DONE]":
                            break
                        chunk = _parse_stream_chunk(data)
                        if chunk is None:
                            continue
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        served_model = chunk.get("model") or served_model
                        delta = _chunk_delta(chunk)
                        if delta:
                            if ttft_ms is None:
                                ttft_ms = _elapsed_ms(started)
                            yield delta
        except GeneratorExit:
            status = "cancelled"
            raise
        except httpx.TimeoutException as exc:
            status = "error"
            error = f"{self.provider} stream timed out after {self.timeout_s:g}s"
            raise ProviderTimeoutError(error) from exc
        except httpx.HTTPError as exc:
            status = "error"
            error = f"{self.provider} stream failed: {exc}"
            raise ProviderError(error) from exc
        except Exception as exc:
            status = "error"
            error = _error_text(exc)
            raise
        finally:
            stream_cached, stream_cache_write = _cache_usage(usage)
            self.meter.record(
                model=served_model or model,
                kind="stream",
                status=status,
                latency_ms=_elapsed_ms(started),
                ttft_ms=ttft_ms,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                cached_tokens=stream_cached,
                cache_write_tokens=stream_cache_write,
                cost_usd=self._registry_cost(
                    served_model or model,
                    usage.get("prompt_tokens"),
                    usage.get("completion_tokens"),
                ),
                provider_cost_usd=_usage_cost(usage),
                error=error,
            )

    def complete_structured[StructuredT: BaseModel](
        self,
        messages: Sequence[Message],
        *,
        model: str,
        output_type: type[StructuredT],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> StructuredT:
        """Completion validated into ``output_type`` (JSON-schema response_format).

        On a validation failure the error is fed back to the model for exactly one
        repair attempt; a second failure raises :class:`StructuredOutputError`.

        Truncated output (the model hit ``max_tokens``, ``finish_reason == "length"``) is a
        distinct failure: the JSON is cut off mid-value, so replaying the *same* budget just
        truncates again. That case is retried once with a larger budget instead of the repair
        prompt, and — if it still overflows — surfaced as a truncation error, not a misleading
        "invalid JSON".
        """
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": output_type.__name__,
                "strict": True,
                "schema": output_type.model_json_schema(),
            },
        }
        conversation = list(messages)
        completion = self.complete(
            conversation,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=response_format,
        )
        try:
            return _validate_structured(completion.text, output_type)
        except ValidationError as first_error:
            if _is_truncated(completion):
                return self._retry_with_larger_budget(
                    conversation, model, max_tokens, temperature, response_format, output_type
                )
            repair_conversation = [
                *conversation,
                Message(role="assistant", content=completion.text or ""),
                Message(role="user", content=_REPAIR_PROMPT.format(error=first_error)),
            ]
            retry = self.complete(
                repair_conversation,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                response_format=response_format,
            )
            try:
                return _validate_structured(retry.text, output_type)
            except ValidationError as second_error:
                raise StructuredOutputError(
                    f"{model} did not produce valid {output_type.__name__} JSON "
                    f"after one repair attempt: {second_error}",
                    raw_text=retry.text,
                    last_error=second_error,
                ) from second_error

    def _retry_with_larger_budget[StructuredT: BaseModel](
        self,
        conversation: list[Message],
        model: str,
        max_tokens: int | None,
        temperature: float | None,
        response_format: dict[str, Any],
        output_type: type[StructuredT],
    ) -> StructuredT:
        """Re-issue the original request with a bigger ``max_tokens`` after a truncated reply."""
        grown = _grown_budget(max_tokens)
        retry = self.complete(
            conversation,
            model=model,
            max_tokens=grown,
            temperature=temperature,
            response_format=response_format,
        )
        try:
            return _validate_structured(retry.text, output_type)
        except ValidationError as error:
            detail = (
                f"still truncated at max_tokens={grown} (finish_reason=length) — the model needs "
                "a larger budget for this schema"
                if _is_truncated(retry)
                else str(error)
            )
            raise StructuredOutputError(
                f"{model} did not produce valid {output_type.__name__} JSON after growing the "
                f"token budget to {grown}: {detail}",
                raw_text=retry.text,
                last_error=error,
            ) from error

    # -- model catalog ---------------------------------------------------------------

    def list_models(self) -> list[ModelInfo]:
        """Model catalog; works without a key on OpenRouter."""
        data = self.raw_models()
        models = [
            ModelInfo(
                id=item["id"],
                name=item.get("name"),
                context_length=item.get("context_length"),
            )
            for item in data.get("data") or []
            if item.get("id")
        ]
        return sorted(models, key=lambda model_info: model_info.id)

    def raw_models(self) -> dict[str, Any]:
        """The raw ``GET /models`` payload — what ``Registry.refresh`` consumes."""
        return self._request_with_retry("GET", "/models", None)

    # -- internals ---------------------------------------------------------------

    def _chat_payload(
        self,
        messages: Sequence[Message],
        model: str,
        max_tokens: int | None,
        temperature: float | None,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [message.to_wire() for message in messages],
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if response_format is not None:
            payload["response_format"] = response_format
        if self.request_usage_accounting:
            payload["usage"] = {"include": True}
        return payload

    def _parse_completion(self, data: dict[str, Any], *, requested_model: str) -> Completion:
        try:
            choice = data["choices"][0]
            message = choice["message"] or {}
            text = message.get("content") or ""
            raw_calls = message.get("tool_calls") or []
            tool_calls = [
                ToolCall.from_wire(item, index=index) for index, item in enumerate(raw_calls)
            ]
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"{self.provider} returned an unexpected response shape"
            ) from exc
        usage = data.get("usage") or {}
        cached_tokens, cache_write_tokens = _cache_usage(usage)
        return Completion(
            text=text,
            model=data.get("model") or requested_model,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            cached_prompt_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
        )

    def _registry_cost(
        self, model_id: str, prompt_tokens: int | None, completion_tokens: int | None
    ) -> float | None:
        entry = self.registry.get(model_id)
        if entry is None:
            return None
        return entry.cost_usd(prompt_tokens, completion_tokens)

    def _require_key(self) -> None:
        if not self.api_key:
            raise MissingKeyError(
                f"No API key found for provider '{self.provider}'. Store one with: "
                f"{self.key_hint} (or set {keys.env_var_name(self.provider)})"
            )

    def _headers(self) -> dict[str, str]:
        headers = dict(self.extra_headers)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request_with_retry(
        self, method: str, path: str, payload: dict[str, Any] | None
    ) -> dict[str, Any]:
        retrying = Retrying(
            retry=retry_if_exception_type(_RETRYABLE),
            stop=stop_after_attempt(self.max_attempts),
            wait=wait_exponential(multiplier=self.backoff_base_s, max=10),
            reraise=True,
        )
        for attempt in retrying:
            with attempt:
                return self._request_once(method, path, payload)
        raise AssertionError("unreachable: tenacity reraises on exhaustion")

    def _request_once(
        self, method: str, path: str, payload: dict[str, Any] | None
    ) -> dict[str, Any]:
        try:
            response = httpx.request(
                method,
                f"{self.base_url}{path}",
                json=payload,
                headers=self._headers(),
                timeout=self.timeout_s,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"{self.provider} request timed out after {self.timeout_s:g}s"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.provider} request failed: {exc}") from exc

        if response.status_code >= 400:
            self._raise_for_status(response)
        try:
            return response.json()
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"{self.provider} returned non-JSON (HTTP {response.status_code})"
            ) from exc

    def _raise_for_status(self, response: httpx.Response) -> None:
        status = response.status_code
        detail = self._error_detail(response)
        if status in (401, 403):
            raise AuthError(
                f"{self.provider} rejected the API key (HTTP {status}): {detail} — "
                f"update it with: {self.key_hint}"
            )
        if status == 429:
            raise RateLimitError(f"{self.provider} rate limit hit (HTTP 429): {detail}")
        if status >= 500:
            raise ServerError(f"{self.provider} server error (HTTP {status}): {detail}")
        raise ProviderError(f"{self.provider} request failed (HTTP {status}): {detail}")

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            error = response.json().get("error")
        except json.JSONDecodeError:
            error = None
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if isinstance(error, str) and error:
            return error
        return response.text[:200] or "no error detail"


def _is_truncated(completion: Completion) -> bool:
    """Whether the completion was cut off by the token limit (OpenRouter normalizes Gemini's
    ``MAX_TOKENS`` etc. to ``length``, but be lenient about the spelling)."""
    return (completion.finish_reason or "").lower() in {"length", "max_tokens"}


def _grown_budget(max_tokens: int | None) -> int:
    """A larger ``max_tokens`` for a truncation retry: double it, but at least 4096 (enough for a
    verdict object plus any reasoning tokens the model spends before the JSON)."""
    if max_tokens is None:
        return 4096
    return min(max(max_tokens * 2, 4096), 16384)


def _validate_structured[StructuredT: BaseModel](
    text: str, output_type: type[StructuredT]
) -> StructuredT:
    return output_type.model_validate_json(_strip_fences(text))


def _strip_fences(text: str) -> str:
    """Models wrap JSON in ``` fences despite instructions; tolerate it."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rstrip()
        if text.endswith("```"):
            text = text[: -len("```")]
    return text.strip()


def _parse_stream_chunk(data: str) -> dict[str, Any] | None:
    try:
        chunk = json.loads(data)
    except json.JSONDecodeError:
        logger.debug("skipping unparseable stream chunk: %.100s", data)
        return None
    return chunk if isinstance(chunk, dict) else None


def _chunk_delta(chunk: dict[str, Any]) -> str | None:
    try:
        choices = chunk.get("choices") or []
        return choices[0].get("delta", {}).get("content") if choices else None
    except (AttributeError, IndexError, TypeError):
        logger.debug("skipping malformed stream choice: %.100s", chunk)
        return None


def _usage_cost(usage: dict[str, Any]) -> float | None:
    cost = usage.get("cost")
    try:
        return float(cost) if cost is not None else None
    except (TypeError, ValueError):
        return None


def _cache_usage(usage: dict[str, Any]) -> tuple[int | None, int | None]:
    """(cache-read tokens, cache-write tokens) from a usage object, whichever dialect.

    OpenAI-style responses put reads under ``prompt_tokens_details.cached_tokens``;
    Anthropic (via LiteLLM/OpenRouter) reports top-level ``cache_read_input_tokens`` /
    ``cache_creation_input_tokens``. Absent fields stay ``None`` — "provider said nothing"
    must not masquerade as a measured cache miss.
    """
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if cached is None:
        cached = usage.get("cache_read_input_tokens")
    write = usage.get("cache_creation_input_tokens")
    return (
        int(cached) if isinstance(cached, (int, float)) else None,
        int(write) if isinstance(write, (int, float)) else None,
    )


def _error_text(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0
