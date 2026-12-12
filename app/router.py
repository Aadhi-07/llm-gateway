import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
import json
import logging
import random
import time
from typing import TypeVar
import uuid

import anyio

from app.circuit_breaker import CircuitBreaker, CircuitState
from app.logging_config import request_id_ctx
from app.providers.base import Provider, ProviderError
from app.schemas import ChatCompletionRequest, ChatCompletionResponse

logger = logging.getLogger("llm_gateway")

_T = TypeVar("_T")

_NON_RETRYABLE_STATUSES = frozenset({400, 401, 403, 404})
_NON_RETRYABLE_CODES = frozenset({"insufficient_quota", "credit_balance_exhausted"})
_MAX_RETRY_AFTER_SECONDS = 5.0
_MID_STREAM_ERROR_CHUNK = (
    "data: "
    + json.dumps(
        {
            "error": {
                "message": "stream interrupted",
                "type": "upstream_error",
                "code": "stream_interrupted",
            }
        }
    )
    + "\n\n"
)


@dataclass(frozen=True, slots=True)
class RouteMetadata:
    """Routing details returned alongside a successful provider response."""

    provider_used: str
    fallback_used: bool
    attempts: int


@dataclass(slots=True)
class OpenedStream:
    """Primed SSE stream after the first chunk succeeded pre-stream checks."""

    first_chunk: str | None
    stream_iter: AsyncIterator[str]
    metadata: RouteMetadata


def is_retryable_error(exc: ProviderError) -> bool:
    """Determine if a ProviderError represents a transient, retryable blip.

    WHY skip retries for 4xx and quota errors:
    Auth failures (401/403), invalid payloads (400/404), and exhausted quotas
    won't fix themselves on a retry; moving to the fallback provider at once
    saves latency and avoids wasted calls.
    """
    if exc.status_code in _NON_RETRYABLE_STATUSES:
        return False
    if exc.code in _NON_RETRYABLE_CODES:
        return False
    return bool(exc.retryable)


async def close_stream_safely(stream_iter: AsyncIterator[str]) -> None:
    """Close an async iterator safely even inside a cancelled task."""
    aclose = getattr(stream_iter, "aclose", None)
    if aclose is not None:
        with anyio.CancelScope(shield=True):
            await aclose()


class Router:
    """Routes chat requests across providers with retries, circuit breakers, and fallback."""

    def __init__(
        self,
        providers: dict[str, Provider],
        provider_order: list[str] | None = None,
        max_retries: int = 2,
        backoff_base_seconds: float = 0.5,
        backoff_max_seconds: float = 4.0,
        cb_failure_threshold: int = 3,
        cb_cooldown_seconds: float = 30.0,
        total_timeout_seconds: float = 90.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter: Callable[[float], float] | None = None,
    ) -> None:
        self._providers = providers
        self._provider_order = (
            provider_order if provider_order is not None else list(providers.keys())
        )
        self._max_retries = max_retries
        self._backoff_base_seconds = backoff_base_seconds
        self._backoff_max_seconds = backoff_max_seconds
        self._total_timeout_seconds = total_timeout_seconds
        self._clock = clock
        self._sleep = sleep
        self._jitter = jitter
        self._breakers: dict[str, CircuitBreaker] = {
            name: CircuitBreaker(
                name=name,
                failure_threshold=cb_failure_threshold,
                cooldown_seconds=cb_cooldown_seconds,
                clock=clock,
            )
            for name in providers
        }

    def get_breaker(self, name: str) -> CircuitBreaker | None:
        """Return the CircuitBreaker for a provider name (useful for inspection/tests)."""
        return self._breakers.get(name)

    def _resolve_candidates(self, pinned_provider: str | None) -> tuple[list[str], str]:
        if pinned_provider is not None and pinned_provider.strip():
            normalized = pinned_provider.strip().lower()
            if normalized not in self._providers:
                raise ProviderError(
                    status_code=400,
                    message=f"Unknown provider: {normalized}",
                    error_type="invalid_request_error",
                    retryable=False,
                    code="unknown_provider",
                )
            return [normalized], normalized

        candidates = [name for name in self._provider_order if name in self._providers]
        primary = candidates[0] if candidates else ""
        return candidates, primary

    def _compute_backoff(self, retry_index: int, exc: ProviderError) -> float:
        if exc.status_code == 429 and exc.retry_after is not None:
            return min(max(exc.retry_after, 0.0), _MAX_RETRY_AFTER_SECONDS)

        raw = min(
            self._backoff_base_seconds * (2**retry_index),
            self._backoff_max_seconds,
        )
        if self._jitter is not None:
            return min(max(self._jitter(raw), 0.0), self._backoff_max_seconds)

        # Equal jitter keeps retries spread out while remaining non-decreasing per step.
        half = raw * 0.5
        return min(half + random.uniform(0.0, half), self._backoff_max_seconds)

    async def _execute_with_resilience(
        self,
        attempt_fn: Callable[[Provider, float], Awaitable[_T]],
        pinned_provider: str | None,
        request_id: str,
    ) -> tuple[_T, RouteMetadata]:
        """Run attempt_fn across candidate providers with breaker, retries, and budget."""
        candidates, primary_name = self._resolve_candidates(pinned_provider)
        if not candidates:
            raise ProviderError(
                status_code=503,
                message="All providers unavailable",
                error_type="api_error",
                retryable=True,
                code="all_providers_unavailable",
            )

        deadline = self._clock() + self._total_timeout_seconds
        total_attempts = 0
        timed_out = False
        max_attempts_per_provider = 1 + self._max_retries

        for provider_name in candidates:
            breaker = self._breakers[provider_name]
            if not breaker.allow_request():
                logger.info(
                    "request_id=%s provider=%s attempt=0 error_type=circuit_open backoff_ms=0.00",
                    request_id,
                    provider_name,
                    extra={
                        "event": "provider_attempt",
                        "provider": provider_name,
                        "attempt": 0,
                        "error_type": "circuit_open",
                        "backoff_ms": 0.0,
                    },
                )
                continue

            provider = self._providers[provider_name]
            for attempt_num in range(1, max_attempts_per_provider + 1):
                remaining = deadline - self._clock()
                if remaining <= 0:
                    timed_out = True
                    break

                total_attempts += 1
                try:
                    result = await attempt_fn(provider, remaining)
                except TimeoutError:
                    exc = ProviderError(
                        status_code=504,
                        message="Upstream request timed out",
                        error_type="timeout_error",
                        retryable=True,
                        code="upstream_timeout",
                    )
                except ProviderError as raised_exc:
                    exc = raised_exc
                else:
                    breaker.record_success()
                    logger.info(
                        "request_id=%s provider=%s attempt=%d error_type=none backoff_ms=0.00",
                        request_id,
                        provider_name,
                        attempt_num,
                        extra={
                            "event": "provider_attempt",
                            "provider": provider_name,
                            "attempt": attempt_num,
                            "error_type": "none",
                            "backoff_ms": 0.0,
                        },
                    )
                    is_pinned = bool(pinned_provider and pinned_provider.strip())
                    meta = RouteMetadata(
                        provider_used=provider_name,
                        fallback_used=(not is_pinned and provider_name != primary_name),
                        attempts=total_attempts,
                    )
                    return result, meta

                retryable = is_retryable_error(exc)
                breaker.record_failure(retryable)

                can_retry = (
                    retryable
                    and attempt_num < max_attempts_per_provider
                    and breaker.state != CircuitState.OPEN
                )
                if not can_retry:
                    logger.warning(
                        "request_id=%s provider=%s attempt=%d error_type=%s backoff_ms=0.00",
                        request_id,
                        provider_name,
                        attempt_num,
                        exc.error_type,
                        extra={
                            "event": "provider_attempt",
                            "provider": provider_name,
                            "attempt": attempt_num,
                            "error_type": exc.error_type,
                            "backoff_ms": 0.0,
                        },
                    )
                    if (deadline - self._clock()) <= 0:
                        timed_out = True
                    break

                delay = self._compute_backoff(attempt_num - 1, exc)
                remaining_after = deadline - self._clock()
                if remaining_after <= 0 or delay >= remaining_after:
                    logger.warning(
                        "request_id=%s provider=%s attempt=%d error_type=%s backoff_ms=0.00",
                        request_id,
                        provider_name,
                        attempt_num,
                        exc.error_type,
                        extra={
                            "event": "provider_attempt",
                            "provider": provider_name,
                            "attempt": attempt_num,
                            "error_type": exc.error_type,
                            "backoff_ms": 0.0,
                        },
                    )
                    timed_out = True
                    break

                backoff_ms = round(delay * 1000, 2)
                logger.warning(
                    "request_id=%s provider=%s attempt=%d error_type=%s backoff_ms=%.2f",
                    request_id,
                    provider_name,
                    attempt_num,
                    exc.error_type,
                    backoff_ms,
                    extra={
                        "event": "provider_attempt",
                        "provider": provider_name,
                        "attempt": attempt_num,
                        "error_type": exc.error_type,
                        "backoff_ms": backoff_ms,
                    },
                )
                await self._sleep(delay)

            if timed_out:
                break

        if timed_out:
            raise ProviderError(
                status_code=504,
                message="Request timed out",
                error_type="timeout_error",
                retryable=True,
                code="total_timeout_exceeded",
                attempts=total_attempts,
            )

        raise ProviderError(
            status_code=503,
            message="All providers unavailable",
            error_type="api_error",
            retryable=True,
            code="all_providers_unavailable",
            attempts=total_attempts,
        )

    async def route_chat(
        self,
        request: ChatCompletionRequest,
        *,
        pinned_provider: str | None = None,
        request_id: str | None = None,
    ) -> tuple[ChatCompletionResponse, RouteMetadata]:
        """Route a non-streaming request and return both response and routing metadata."""
        req_id = request_id or request_id_ctx.get() or str(uuid.uuid4())

        async def _attempt(provider: Provider, remaining: float) -> ChatCompletionResponse:
            return await asyncio.wait_for(provider.chat(request), timeout=remaining)

        return await self._execute_with_resilience(_attempt, pinned_provider, req_id)

    async def chat(
        self,
        request: ChatCompletionRequest,
        *,
        pinned_provider: str | None = None,
        request_id: str | None = None,
    ) -> ChatCompletionResponse:
        """Route a non-streaming chat completion request."""
        response, _ = await self.route_chat(
            request, pinned_provider=pinned_provider, request_id=request_id
        )
        return response

    async def open_stream(
        self,
        request: ChatCompletionRequest,
        *,
        pinned_provider: str | None = None,
        request_id: str | None = None,
    ) -> OpenedStream:
        """Prime a streaming request before SSE headers are sent.

        WHY retries and fallback stop after the first chunk:
        Once the first SSE chunk is sent, HTTP 200 streaming has started and
        switching providers mid-stream would splice two incompatible answers
        together. Any failure before the first chunk can still retry or fail
        over cleanly; any failure after must end with an SSE error + [DONE].
        """
        req_id = request_id or request_id_ctx.get() or str(uuid.uuid4())

        async def _attempt(
            provider: Provider, remaining: float
        ) -> tuple[str | None, AsyncIterator[str]]:
            stream_iter = provider.stream_chat(request)
            try:
                first_chunk: str | None = await asyncio.wait_for(
                    anext(stream_iter), timeout=remaining
                )
            except StopAsyncIteration:
                first_chunk = None
            except BaseException:
                await close_stream_safely(stream_iter)
                raise
            return first_chunk, stream_iter

        (first_chunk, stream_iter), meta = await self._execute_with_resilience(
            _attempt, pinned_provider, req_id
        )
        return OpenedStream(
            first_chunk=first_chunk,
            stream_iter=stream_iter,
            metadata=meta,
        )

    async def stream_chat(
        self,
        request: ChatCompletionRequest,
        *,
        pinned_provider: str | None = None,
        request_id: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield SSE chunks with pre-stream resilience and mid-stream error safety."""
        opened = await self.open_stream(
            request, pinned_provider=pinned_provider, request_id=request_id
        )
        try:
            if opened.first_chunk is not None:
                yield opened.first_chunk
            async for chunk in opened.stream_iter:
                yield chunk
        except Exception:
            # Mid-stream failure: never switch providers after tokens started flowing.
            yield _MID_STREAM_ERROR_CHUNK
            yield "data: [DONE]\n\n"
        finally:
            await close_stream_safely(opened.stream_iter)
