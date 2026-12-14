from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import time
from typing import Annotated
import uuid

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx

from app.auth import GatewayAuthMiddleware
from app.config import settings
from app.logging_config import (
    RequestIDMiddleware,
    configure_logging,
    request_id_ctx,
)
from app.providers.base import ProviderError
from app.providers.registry import build_provider_registry
from app.router import Router, _MID_STREAM_ERROR_CHUNK, close_stream_safely
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    HealthResponse,
)

configure_logging(settings.log_level)
logger = logging.getLogger("llm_gateway")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create one shared AsyncClient on startup and close it on shutdown.

    WHY reuse one AsyncClient:
    Sharing a single client across requests pools TCP/TLS connections for lower
    latency and avoids exhausting sockets under load.
    """
    timeout = httpx.Timeout(
        timeout=settings.request_timeout_read,
        connect=settings.request_timeout_connect,
    )
    http_client = httpx.AsyncClient(timeout=timeout)
    providers = build_provider_registry(http_client, settings)
    app.state.http_client = http_client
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
    if settings.gateway_api_key is None:
        if settings.require_gateway_api_key:
            raise RuntimeError(
                "GATEWAY_API_KEY is required when REQUIRE_GATEWAY_API_KEY=true; "
                "refusing to start without authentication."
            )
        logger.warning("GATEWAY_API_KEY is not set; /v1/* authentication is disabled")
    try:
        yield
    finally:
        await http_client.aclose()


# WHY FastAPI:
# FastAPI is async-first (built on Starlette/ASGI) and uses Pydantic v2
# natively, which makes it ideal for I/O-bound LLM proxying with low RAM usage.
app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)
app.add_middleware(GatewayAuthMiddleware)
app.add_middleware(RequestIDMiddleware)


@app.exception_handler(ProviderError)
async def provider_error_handler(
    request: Request, exc: ProviderError
) -> JSONResponse:
    """Return OpenAI-style error JSON whenever a ProviderError is raised."""
    return JSONResponse(
        status_code=exc.status_code,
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


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    http_request: Request,
    http_response: Response,
    router: Annotated[Router, Depends(get_router)],
) -> ChatCompletionResponse | StreamingResponse:
    """Route non-streaming or SSE streaming chat completion requests."""
    start = time.perf_counter()
    request_id = request_id_ctx.get() or str(uuid.uuid4())
    method = http_request.method
    path = http_request.url.path
    pinned_provider = (http_request.headers.get("X-Gateway-Provider") or "").strip() or None

    if not request.stream:
        try:
            chat_response, meta = await router.route_chat(
                request, pinned_provider=pinned_provider, request_id=request_id
            )
        except ProviderError as exc:
            _log_request_completed(
                level=logging.WARNING,
                request_id=request_id,
                method=method,
                path=path,
                status=exc.status_code,
                provider_used=None,
                fallback_used=False,
                attempts=exc.attempts or 0,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                stream=False,
            )
            raise

        http_response.headers["X-Gateway-Provider-Used"] = meta.provider_used
        http_response.headers["X-Gateway-Fallback"] = (
            "true" if meta.fallback_used else "false"
        )
        usage = chat_response.usage
        _log_request_completed(
            level=logging.INFO,
            request_id=request_id,
            method=method,
            path=path,
            status=200,
            provider_used=meta.provider_used,
            fallback_used=meta.fallback_used,
            attempts=meta.attempts,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            stream=False,
            prompt_tokens=usage.prompt_tokens if usage is not None else None,
            completion_tokens=usage.completion_tokens if usage is not None else None,
            total_tokens=usage.total_tokens if usage is not None else None,
        )
        return chat_response

    try:
        opened = await router.open_stream(
            request, pinned_provider=pinned_provider, request_id=request_id
        )
    except ProviderError as exc:
        _log_request_completed(
            level=logging.WARNING,
            request_id=request_id,
            method=method,
            path=path,
            status=exc.status_code,
            provider_used=None,
            fallback_used=False,
            attempts=exc.attempts or 0,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
            stream=True,
        )
        raise

    time_to_first_chunk_ms = round((time.perf_counter() - start) * 1000, 2)
    meta = opened.metadata

    async def event_stream() -> AsyncIterator[str]:
        completed = False
        try:
            if await http_request.is_disconnected():
                return
            if opened.first_chunk is not None:
                yield opened.first_chunk
            async for chunk in opened.stream_iter:
                if await http_request.is_disconnected():
                    return
                yield chunk
            completed = True
        except Exception:
            # Mid-stream failure after headers/first chunk: emit error event + [DONE].
            yield _MID_STREAM_ERROR_CHUNK
            yield "data: [DONE]\n\n"
            completed = True
        finally:
            await close_stream_safely(opened.stream_iter)
            _log_request_completed(
                level=logging.INFO,
                request_id=request_id,
                method=method,
                path=path,
                status=200,
                provider_used=meta.provider_used,
                fallback_used=meta.fallback_used,
                attempts=meta.attempts,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
                stream=True,
                time_to_first_chunk_ms=time_to_first_chunk_ms,
                client_disconnected=not completed,
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Gateway-Provider-Used": meta.provider_used,
            "X-Gateway-Fallback": "true" if meta.fallback_used else "false",
        },
    )
