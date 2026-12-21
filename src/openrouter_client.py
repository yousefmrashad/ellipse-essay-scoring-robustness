"""OpenRouter chat completions client for the essay scorer.

Provider pinning is optional: give ``provider_endpoint`` (one endpoint
slug, fallbacks off) and every request either runs there or fails
instead of silently changing provider. Temperature and ``max_tokens``
can be set per call.

The SDK owns transport concerns (pooling, timeouts, typed errors) and
retries establishing the request, which is the only part that can be
replayed safely: once a response is being consumed, a failure
surfaces to the caller instead of silently restarting generation.

SDK types stop at this module's edge; callers get :class:`Chunk`,
:class:`Usage`, and :class:`LlmError`. The scorer uses
:meth:`OpenRouterClient.complete_structured` for JSON-schema replies.
"""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any, TypeVar, cast

from openrouter import OpenRouter, components
from openrouter.errors import NoResponseError, OpenRouterError
from openrouter.utils.retries import BackoffStrategy, RetryConfig
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# {"role": "system" | "user" | "assistant", "content": "..."}
Message = dict[str, str]

# 4xx other than 429 means the request or the account is wrong; retrying only
# delays the error the caller needs to see.
_HINTS = {
    401: " (check the API key)",
    402: " (out of credits)",
    403: " (key lacks access to this model)",
    404: " (unknown model id)",
    429: " (rate limited)",
}


class LlmError(RuntimeError):
    """OpenRouter rejected the request, or the stream failed partway through."""


class Usage(BaseModel):
    """Token counts for one completion, as reported by OpenRouter."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class Chunk(BaseModel):
    """One increment of a completion.

    ``text`` is usually set; ``finish_reason`` and ``usage`` only on the last
    events, so callers that just want the answer can ignore both.
    """

    text: str = ""
    finish_reason: str | None = None
    usage: Usage | None = None


class TokenBucket:
    """Async token bucket, one per process.

    OpenRouter has no client-side quota, so requests are shaped locally. The
    bucket bounds request *starts*: acquire one token per call, not per output
    token, so one long call cannot starve queued scoring calls.
    """

    def __init__(self, *, capacity: float, refill_per_second: float) -> None:
        if capacity <= 0 or refill_per_second <= 0:
            raise ValueError("capacity and refill rate must be positive")
        self._capacity = capacity
        self._rate = refill_per_second
        self._tokens = capacity
        self._updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: float = 1.0) -> None:
        # A request larger than the bucket capacity can never accumulate
        # ``tokens`` credits; debit at most the capacity instead.
        required = min(tokens, self._capacity)
        while True:
            async with self._lock:
                now = time.monotonic()
                self._tokens = min(
                    self._capacity, self._tokens + (now - self._updated) * self._rate
                )
                self._updated = now
                if self._tokens >= required:
                    self._tokens -= required
                    return
                wait = (required - self._tokens) / self._rate
            logger.warning("LLM rate limit reached, waiting %.2fs", wait)
            await asyncio.sleep(wait)


def _wire_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Shape-only schema for endpoints that reject constraint keywords.

    Removes numeric/length constraint keywords from a copy of the
    schema and sets ``additionalProperties=False`` on objects. Range
    validation remains authoritative locally via model_validate_json.
    """
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key in {"minimum", "maximum", "multipleOf", "minLength", "maxLength"}:
            continue
        if isinstance(value, dict):
            cleaned[key] = _wire_schema(value)
        elif isinstance(value, list):
            cleaned[key] = [
                _wire_schema(item) if isinstance(item, dict) else item for item in value
            ]
        else:
            cleaned[key] = value
    if cleaned.get("type") == "object" and "properties" in cleaned:
        cleaned["additionalProperties"] = False
    return cleaned


class OpenRouterClient:
    """Streaming chat client bound to one model and one API key.

    The rate limiter is owned by the caller, not built here: request budget is
    a deployment concern, and one bucket can govern every client in a process.

    If ``provider_endpoint`` is given (a full provider/variant slug such
    as ``relace/prime``), every request pins that single endpoint with
    ``only`` and ``order`` set to it and fallbacks off, so a request
    either runs there or fails instead of silently changing provider.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout: float = 120.0,
        limiter: TokenBucket | None = None,
        referer: str | None = None,
        title: str | None = None,
        server_url: str | None = None,
        provider_endpoint: str | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("an OpenRouter API key is required")
        if not model:
            raise ValueError("a generation model id is required")
        if provider_endpoint is not None and not provider_endpoint.strip():
            raise ValueError(
                "a provider endpoint slug is required when provider "
                "pinning is requested"
            )

        self._model = model
        self._limiter = limiter
        self._provider_endpoint = (
            provider_endpoint.strip() if provider_endpoint is not None else None
        )
        self._provider_preferences = (
            components.ProviderPreferences(
                only=[provider_endpoint.strip()],
                order=[provider_endpoint.strip()],
                allow_fallbacks=False,
            )
            if provider_endpoint is not None
            else None
        )
        self._sdk = OpenRouter(
            api_key=api_key,
            # Optional attribution, shown on the OpenRouter activity page.
            http_referer=referer,
            x_open_router_title=title,
            server_url=server_url,
            timeout_ms=int(timeout * 1000),
            retry_config=RetryConfig(
                strategy="backoff",
                backoff=BackoffStrategy(
                    initial_interval=1_000,
                    max_interval=10_000,
                    exponent=2.0,
                    max_elapsed_time=30_000,
                ),
                retry_connection_errors=True,
            ),
        )

    def _request_kwargs(
        self, temperature: float | None, max_tokens: int | None = None
    ) -> dict[str, Any]:
        """Optional per-request send_async kwargs: provider pin, temperature, max_tokens."""
        kwargs: dict[str, Any] = {}
        if self._provider_preferences is not None:
            kwargs["provider"] = self._provider_preferences
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return kwargs

    async def aclose(self) -> None:
        """Release the SDK's HTTP connections."""
        await self._sdk.__aexit__(None, None, None)

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Chunk:
        """Run one non-streamed completion and return it whole."""
        chosen_model = model or self._model
        logger.info(
            "completion start model=%s messages=%d", chosen_model, len(messages)
        )
        if self._limiter is not None:
            await self._limiter.acquire()
        try:
            result = await self._sdk.chat.send_async(
                messages=cast(Any, list(messages)),
                model=chosen_model,
                stream=False,
                **self._request_kwargs(temperature, max_tokens),
            )
        except (OpenRouterError, NoResponseError) as exc:
            logger.warning("completion rejected: %s", _describe(exc))
            raise LlmError(_describe(exc)) from exc

        completion = cast(Any, result)
        if not completion.choices:
            raise LlmError(f"OpenRouter returned no choices for {chosen_model}")

        choice = completion.choices[0]
        finish_reason = (
            str(choice.finish_reason) if choice.finish_reason is not None else None
        )
        usage = _usage_of(completion.usage)
        logger.info(
            "completion end model=%s finish_reason=%s usage=%s",
            chosen_model,
            finish_reason,
            usage,
        )
        return Chunk(
            text=_content_text(choice.message.content),
            finish_reason=finish_reason,
            usage=usage,
        )

    async def complete_structured(
        self,
        messages: Sequence[Message],
        schema: type[T],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> T:
        """Run one completion constrained to ``schema`` and parse it."""
        chosen_model = model or self._model
        logger.info(
            "structured completion start model=%s schema=%s messages=%d",
            chosen_model,
            schema.__name__,
            len(messages),
        )
        # Relace rejects pinned structured requests whose schema
        # carries numeric/length constraint keywords; send it a
        # shape-only schema and rely on local validation for ranges.
        wire_schema = (
            _wire_schema(schema.model_json_schema())
            if self._provider_endpoint == "relace/prime"
            else schema.model_json_schema()
        )
        response_format = components.ChatFormatJSONSchemaConfig(
            type="json_schema",
            json_schema=components.ChatJSONSchemaConfig(
                name=schema.__name__[:64],
                schema_=wire_schema,
                strict=True,
            ),
        )
        if self._limiter is not None:
            await self._limiter.acquire()
        try:
            result = await self._sdk.chat.send_async(
                messages=cast(Any, list(messages)),
                model=chosen_model,
                stream=False,
                response_format=response_format,
                **self._request_kwargs(temperature, max_tokens),
            )
        except (OpenRouterError, NoResponseError) as exc:
            logger.warning("structured completion rejected: %s", _describe(exc))
            raise LlmError(_describe(exc)) from exc

        completion = cast(Any, result)
        if not completion.choices:
            raise LlmError(f"OpenRouter returned no choices for {chosen_model}")

        text = _content_text(completion.choices[0].message.content)
        try:
            parsed = schema.model_validate_json(text)
        except ValidationError as exc:
            logger.warning("structured output failed validation: %s", exc)
            raise LlmError(f"{schema.__name__} validation failed: {exc}") from exc
        logger.info(
            "structured completion end model=%s schema=%s usage=%s",
            chosen_model,
            schema.__name__,
            _usage_of(completion.usage),
        )
        return parsed

    async def stream_chat(
        self,
        messages: Sequence[Message],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[Chunk]:
        """Yield :class:`Chunk` objects as the completion arrives."""
        chosen_model = model or self._model
        logger.info(
            "chat stream start model=%s messages=%d", chosen_model, len(messages)
        )
        if self._limiter is not None:
            await self._limiter.acquire()
        try:
            stream = await self._sdk.chat.send_async(
                # The SDK types messages as its own pydantic union; plain dicts
                # are validated at runtime, so the cast only satisfies the
                # overloads and keeps SDK types out of our callers.
                messages=cast(Any, list(messages)),
                model=chosen_model,
                stream=True,
                # Without this a streamed response reports no token counts.
                stream_options=components.ChatStreamOptions(include_usage=True),
                **self._request_kwargs(temperature, max_tokens),
            )
        except (OpenRouterError, NoResponseError) as exc:
            logger.warning("chat stream rejected: %s", _describe(exc))
            raise LlmError(_describe(exc)) from exc

        finish_reason: str | None = None
        usage: Usage | None = None
        completed = False

        # Closing the stream releases the response. An abandoned generator
        # now cancels promptly instead of draining the completion we would
        # still be billed for.
        try:
            async with stream:
                try:
                    async for event in stream:
                        for chunk in _to_chunks(event):
                            finish_reason = chunk.finish_reason or finish_reason
                            usage = chunk.usage or usage
                            yield chunk
                except (OpenRouterError, NoResponseError) as exc:
                    logger.warning("chat stream failed mid-stream: %s", _describe(exc))
                    raise LlmError(_describe(exc)) from exc
            completed = True
        finally:
            # Reached on early close too, so a disconnect is still accounted for.
            logger.info(
                "chat stream end model=%s completed=%s finish_reason=%s usage=%s",
                chosen_model,
                completed,
                finish_reason,
                usage,
            )


def _content_text(content: object) -> str:
    # A completion's content is either text or a list of content parts; the
    # structured calls only ever ask for text.
    return content if isinstance(content, str) else ""


def _usage_of(usage: components.ChatUsage | None) -> Usage | None:
    if usage is None:
        return None
    return Usage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
    )


def _to_chunks(event: components.ChatStreamChunk) -> list[Chunk]:
    if event.error is not None:
        raise LlmError(
            f"OpenRouter stream error {event.error.code}: {event.error.message}"
        )

    chunks: list[Chunk] = []
    for choice in event.choices:
        delta = choice.delta
        # ``content`` is OptionalNullable: the SDK fills it with an UNSET
        # sentinel when absent, so ``is None`` would treat a usage-only chunk
        # as having text. Only ``content`` too -- a reasoning model's
        # ``delta.reasoning`` is not part of the answer.
        text = delta.content if isinstance(delta.content, str) else ""
        if text or choice.finish_reason:
            chunks.append(Chunk(text=text, finish_reason=choice.finish_reason))

    if event.usage is not None:
        chunks.append(
            Chunk(
                usage=Usage(
                    prompt_tokens=event.usage.prompt_tokens,
                    completion_tokens=event.usage.completion_tokens,
                    total_tokens=event.usage.total_tokens,
                )
            )
        )
    return chunks


def _describe(exc: OpenRouterError | NoResponseError) -> str:
    if isinstance(exc, NoResponseError):
        return f"OpenRouter no response: {exc.message}"
    return (
        f"OpenRouter {exc.status_code}{_HINTS.get(exc.status_code, '')}: {exc.message}"
    )
