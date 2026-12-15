import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
import time
from typing import Annotated
import uuid

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx

from app.admin import admin_router
from app.auth import AuthContext, GatewayAuthError, require_api_key
from app.config import settings
from app.db import create_engine_and_session_factory
from app.logging_config import (
    RequestIDMiddleware,
    configure_logging,
    request_id_ctx,
)
from app.providers.base import ProviderError
from app.providers.registry import build_provider_registry
from app.pricing import compute_estimated_tokens
from app.ratelimit import (
    RateLimitError,
    RateLimitLease,
    RateLimiterUnavailableError,
    create_redis_client,
    enforce_rate_limits,
)
from app.rollup import run_daily_rollup_loop
from app.router import Router, _MID_STREAM_ERROR_CHUNK, close_stream_safely
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    HealthResponse,
)
from app.usage import flush_background_tasks, schedule_usage_log

configure_logging(settings.log_level)
logger = logging.getLogger("llm_gateway")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize shared HTTP client, DB engine, and router on startup."""
    timeout = httpx.Timeout(
        timeout=settings.request_timeout_read,
        connect=settings.request_timeout_connect,
    )
    http_client = httpx.AsyncClient(timeout=timeout)
    providers = build_provider_registry(http_client, settings)
    db_engine, session_factory = create_engine_and_session_factory(settings.database_url)
    redis_client = create_redis_client(
        settings.redis_url, settings.redis_timeout_seconds
    )

    app.state.http_client = http_client
    app.state.db_engine = db_engine
    app.state.session_factory = session_factory
    app.state.redis_client = redis_client
    app.state.background_tasks = set()
    app.state.last_used_seen = {}
    app.state.providers = providers
    app.state.router = Router(
        providers=providers,
        provider_order=settings.provider_list,
        max_retries=settings.max_retries,
        backoff_base_seconds=settings.backoff_base_seconds,
        backoff_max_seconds=settings.backoff_max_seconds,
        cb_failure_threshold=settings.cb_failure_threshold,
        cb_cooldown_seconds=settings.cb_cooldown_seconds,
        total_timeout_seconds=settings.total_timeout_seconds,
    )
    if settings.legacy_shared_key_enabled:
        if settings.gateway_api_key is not None:
            logger.warning(
                "LEGACY_SHARED_KEY_ENABLED=true; legacy shared GATEWAY_API_KEY "
                "authentication is active for migration."
            )
        else:
            logger.warning(
                "LEGACY_SHARED_KEY_ENABLED=true, but GATEWAY_API_KEY is unset."
            )
    rollup_task = asyncio.create_task(run_daily_rollup_loop(session_factory))
    try:
        yield
    finally:
        rollup_task.cancel()
        try:
            await rollup_task
        except asyncio.CancelledError:
            pass
        await flush_background_tasks(app)
        await redis_client.aclose()
        await db_engine.dispose()
        await http_client.aclose()


# WHY FastAPI:
# FastAPI is async-first (built on Starlette/ASGI) and uses Pydantic v2
# natively, which makes it ideal for I/O-bound LLM proxying with low RAM usage.
app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
app.add_middleware(RequestIDMiddleware)
app.include_router(admin_router)


@app.exception_handler(GatewayAuthError)
async def auth_error_handler(
    request: Request, exc: GatewayAuthError
) -> JSONResponse:
    """Return consistent OpenAI-style 401 JSON for all auth failures."""
    return JSONResponse(
        status_code=401,
        content={
            "error": {
                "message": "Invalid or missing API key",
                "type": "authentication_error",
                "code": "invalid_api_key",
            }
        },
    )


@app.exception_handler(RateLimitError)
async def rate_limit_error_handler(
    request: Request, exc: RateLimitError
) -> JSONResponse:
    """Return OpenAI-style 429 JSON with Retry-After and rate-limit headers."""
    headers = dict(exc.headers)
    headers["Retry-After"] = str(exc.retry_after)
    return JSONResponse(
        status_code=429,
        headers=headers,
        content={
            "error": {
                "message": exc.message,
                "type": "rate_limit_error",
                "code": exc.code,
            }
        },
    )


@app.exception_handler(RateLimiterUnavailableError)
async def rate_limiter_unavailable_handler(
    request: Request, exc: RateLimiterUnavailableError
) -> JSONResponse:
    """Return 503 when Redis fails under RATE_LIMIT_FAIL_MODE=closed."""
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "message": "Rate limiter unavailable",
                "type": "api_error",
                "code": "rate_limiter_unavailable",
            }
        },
    )


@app.exception_handler(ProviderError)
async def provider_error_handler(
    request: Request, exc: ProviderError
) -> JSONResponse:
    """Return OpenAI-style error JSON whenever a ProviderError is raised."""
    headers: dict[str, str] = dict(getattr(request.state, "rate_limit_headers", {}))
    return JSONResponse(
        status_code=exc.status_code,
        headers=headers,
        content={
            "error": {
                "message": exc.message,
                "type": exc.error_type,
                "code": exc.code,
            }
        },
    )


def get_router(request: Request) -> Router:
    """Resolve the shared Router instance from application state.

    WHY FastAPI Depends():
    Injecting the Router lets tests swap in a custom Router (with fake
    providers and fake clocks) via app.dependency_overrides.
    """
    return request.app.state.router


@app.get("/")
async def root() -> dict[str, str]:
    # WHY GET /:
    # Provides a friendly landing response with links to docs and health
    # when someone opens the gateway URL in a browser instead of a 404.
    return {
        "service": "llm-gateway",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/favicon.ico", status_code=204, include_in_schema=False)
async def favicon() -> Response:
    # WHY GET /favicon.ico:
    # Browsers automatically request /favicon.ico; returning 204 No Content
    # avoids noisy 404 log entries without shipping an icon file.
    return Response(status_code=204)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness check used by Docker, Caddy, and load balancers."""
    logger.debug(
        "method=GET path=/health status=200",
        extra={
            "event": "request_completed",
            "method": "GET",
            "path": "/health",
            "status": 200,
        },
    )
    return HealthResponse(status="ok", service=settings.app_name)


def _log_request_completed(
    *,
    level: int,
    request_id: str,
    method: str,
    path: str,
    status: int,
    provider_used: str | None,
    fallback_used: bool,
    attempts: int,
    latency_ms: float,
    stream: bool,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    usage_source: str | None = None,
    time_to_first_chunk_ms: float | None = None,
    client_disconnected: bool = False,
) -> None:
    """Emit the single structured request_completed summary log line."""
    extra: dict[str, object] = {
        "event": "request_completed",
        "method": method,
        "path": path,
        "status": status,
        "provider_used": provider_used,
        "fallback_used": fallback_used,
        "attempts": attempts,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "stream": stream,
    }
    if usage_source is not None:
        extra["usage_source"] = usage_source
    if stream:
        extra["time_to_first_chunk_ms"] = time_to_first_chunk_ms
    if client_disconnected:
        extra["client_disconnected"] = True

    parts = [
        f"request_id={request_id}",
        f"provider_used={provider_used or 'none'}",
        f"fallback={str(fallback_used).lower()}",
        f"attempts={attempts}",
        f"status={status}",
        f"latency_ms={latency_ms:.2f}",
    ]
    if time_to_first_chunk_ms is not None:
        parts.append(f"time_to_first_chunk_ms={time_to_first_chunk_ms:.2f}")
    if client_disconnected:
        parts.append("client_disconnected=true")

    logger.log(level, " ".join(parts), extra=extra)


def _record_request_completed(
    app_instance: FastAPI,
    *,
    level: int,
    request_id: str,
    auth: AuthContext,
    method: str,
    path: str,
    status: int,
    provider_used: str | None,
    model: str | None,
    fallback_used: bool,
    attempts: int,
    latency_ms: float,
    stream: bool,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    usage_source: str | None = None,
    time_to_first_chunk_ms: float | None = None,
    client_disconnected: bool = False,
) -> None:
    """Emit request_completed log line and enqueue matching usage_logs row."""
    _log_request_completed(
        level=level,
        request_id=request_id,
        method=method,
        path=path,
        status=status,
        provider_used=provider_used,
        fallback_used=fallback_used,
        attempts=attempts,
        latency_ms=latency_ms,
        stream=stream,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        usage_source=usage_source,
        time_to_first_chunk_ms=time_to_first_chunk_ms,
        client_disconnected=client_disconnected,
    )
    schedule_usage_log(
        app_instance,
        request_id=request_id,
        tenant_id=auth.tenant_id,
        api_key_id=auth.api_key_id,
        provider=provider_used,
        model=model,
        status=status,
        latency_ms=latency_ms,
        time_to_first_chunk_ms=time_to_first_chunk_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        usage_source=usage_source,
        stream=stream,
        fallback_used=fallback_used,
    )


@dataclass(slots=True)
class _StreamMeterState:
    model: str | None
    completion_chars: int = 0
    usage: tuple[int, int, int] | None = None


def _process_stream_chunk(
    chunk: str,
    state: _StreamMeterState,
    *,
    client_include_usage: bool,
) -> str | None:
    """Extract usage/char counts from an SSE chunk and strip usage unless requested."""
    if not chunk.startswith("data: "):
        return chunk
    raw_data = chunk[6:].strip()
    if raw_data == "[DONE]":
        return chunk

    try:
        payload = json.loads(raw_data)
    except ValueError:
        return chunk
    if not isinstance(payload, dict):
        return chunk

    chunk_model = payload.get("model")
    if isinstance(chunk_model, str) and chunk_model.strip():
        state.model = chunk_model.strip()

    choices = payload.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                state.completion_chars += len(delta["content"])

    usage = payload.get("usage")
    if isinstance(usage, dict) and (
        usage.get("prompt_tokens") is not None
        or usage.get("completion_tokens") is not None
    ):
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        tt = int(
            usage.get("total_tokens")
            if usage.get("total_tokens") is not None
            else (pt + ct)
        )
        state.usage = (pt, ct, tt)

        if not client_include_usage:
            if not choices:
                return None
            payload.pop("usage", None)
            return f"data: {json.dumps(payload)}\n\n"

    return chunk


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    http_request: Request,
    http_response: Response,
    auth: Annotated[AuthContext, Depends(require_api_key)],
    rate_limit: Annotated[RateLimitLease, Depends(enforce_rate_limits)],
    router: Annotated[Router, Depends(get_router)],
) -> ChatCompletionResponse | StreamingResponse:
    """Route non-streaming or SSE streaming chat completion requests."""
    start = time.perf_counter()
    request_id = request_id_ctx.get() or str(uuid.uuid4())
    method = http_request.method
    path = http_request.url.path
    pinned_provider = (http_request.headers.get("X-Gateway-Provider") or "").strip() or None
    prompt_chars = sum(len(message.content) for message in request.messages)

    if not request.stream:
        try:
            chat_response, meta = await router.route_chat(
                request, pinned_provider=pinned_provider, request_id=request_id
            )
        except ProviderError as exc:
            _record_request_completed(
                http_request.app,
                level=logging.WARNING,
                request_id=request_id,
                auth=auth,
                method=method,
                path=path,
                status=exc.status_code,
                provider_used=None,
                model=request.model,
                fallback_used=False,
                attempts=exc.attempts or 0,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                stream=False,
            )
            raise

        for header_name, header_value in rate_limit.headers.items():
            http_response.headers[header_name] = header_value
        http_response.headers["X-Gateway-Provider-Used"] = meta.provider_used
        http_response.headers["X-Gateway-Fallback"] = (
            "true" if meta.fallback_used else "false"
        )
        usage = chat_response.usage
        if usage is not None:
            prompt_tokens = usage.prompt_tokens
            completion_tokens = usage.completion_tokens
            total_tokens = usage.total_tokens
            usage_source = "provider"
        else:
            completion_chars = sum(
                len(choice.message.content) for choice in chat_response.choices
            )
            prompt_tokens, completion_tokens, total_tokens = compute_estimated_tokens(
                prompt_chars, completion_chars
            )
            usage_source = "estimated"

        _record_request_completed(
            http_request.app,
            level=logging.INFO,
            request_id=request_id,
            auth=auth,
            method=method,
            path=path,
            status=200,
            provider_used=meta.provider_used,
            model=chat_response.model,
            fallback_used=meta.fallback_used,
            attempts=meta.attempts,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            stream=False,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            usage_source=usage_source,
        )
        return chat_response

    try:
        opened = await router.open_stream(
            request, pinned_provider=pinned_provider, request_id=request_id
        )
    except ProviderError as exc:
        _record_request_completed(
            http_request.app,
            level=logging.WARNING,
            request_id=request_id,
            auth=auth,
            method=method,
            path=path,
            status=exc.status_code,
            provider_used=None,
            model=request.model,
            fallback_used=False,
            attempts=exc.attempts or 0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            stream=True,
        )
        raise

    time_to_first_chunk_ms = round((time.perf_counter() - start) * 1000, 2)
    meta = opened.metadata
    client_include_usage = bool(
        isinstance(request.stream_options, dict)
        and request.stream_options.get("include_usage")
    )
    meter_state = _StreamMeterState(model=request.model)
    # Transfer concurrency slot ownership to event_stream() so the slot stays
    # held until the stream finishes, errors, or the client disconnects.
    rate_limit.transferred_to_stream = True

    async def event_stream() -> AsyncIterator[str]:
        completed = False
        try:
            if await http_request.is_disconnected():
                return
            if opened.first_chunk is not None:
                out_first = _process_stream_chunk(
                    opened.first_chunk,
                    meter_state,
                    client_include_usage=client_include_usage,
                )
                if out_first is not None:
                    yield out_first
            async for chunk in opened.stream_iter:
                if await http_request.is_disconnected():
                    return
                out_chunk = _process_stream_chunk(
                    chunk,
                    meter_state,
                    client_include_usage=client_include_usage,
                )
                if out_chunk is not None:
                    yield out_chunk
            completed = True
        except Exception:
            # Mid-stream failure after headers/first chunk: emit error event + [DONE].
            yield _MID_STREAM_ERROR_CHUNK
            yield "data: [DONE]\n\n"
            completed = True
        finally:
            await close_stream_safely(opened.stream_iter)
            await rate_limit.release()
            if meter_state.usage is not None:
                pt, ct, tt = meter_state.usage
                stream_usage_source = "provider"
            else:
                pt, ct, tt = compute_estimated_tokens(
                    prompt_chars, meter_state.completion_chars
                )
                stream_usage_source = "estimated"
            _record_request_completed(
                http_request.app,
                level=logging.INFO,
                request_id=request_id,
                auth=auth,
                method=method,
                path=path,
                status=200,
                provider_used=meta.provider_used,
                model=meter_state.model or request.model,
                fallback_used=meta.fallback_used,
                attempts=meta.attempts,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                stream=True,
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=tt,
                usage_source=stream_usage_source,
                time_to_first_chunk_ms=time_to_first_chunk_ms,
                client_disconnected=not completed,
            )

    stream_headers = {
        **rate_limit.headers,
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "X-Gateway-Provider-Used": meta.provider_used,
        "X-Gateway-Fallback": "true" if meta.fallback_used else "false",
    }
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers=stream_headers,
    )
