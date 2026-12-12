from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import time
from typing import Annotated
import uuid

import anyio
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx

from app.config import settings
from app.providers.base import Provider, ProviderError
from app.providers.registry import build_provider_registry
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    HealthResponse,
)

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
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
    app.state.http_client = http_client
    app.state.providers = build_provider_registry(http_client, settings)
    try:
        yield
    finally:
        await http_client.aclose()


# WHY FastAPI:
# FastAPI is async-first (built on Starlette/ASGI) and uses Pydantic v2
# natively, which makes it ideal for I/O-bound LLM proxying with low RAM usage.
app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)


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


def get_provider(request: Request) -> Provider:
    """Resolve the active LLM provider from X-Gateway-Provider or DEFAULT_PROVIDER.

    WHY FastAPI Depends():
    Reading the header and registry inside Depends() keeps routing out of
    the endpoint and lets tests swap providers via app.dependency_overrides.
    """
    header_provider = (request.headers.get("X-Gateway-Provider") or "").strip().lower()
    requested = header_provider or settings.default_provider.strip().lower()
    registry: dict[str, Provider] = request.app.state.providers
    provider = registry.get(requested)
    if provider is None:
        logger.warning("provider=%s status=400 code=unknown_provider", requested)
        raise ProviderError(
            status_code=400,
            message=f"Unknown provider: {requested}",
            error_type="invalid_request_error",
            retryable=False,
            code="unknown_provider",
        )
    return provider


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
    return HealthResponse(status="ok", service=settings.app_name)


async def _close_stream(stream_iter: AsyncIterator[str]) -> None:
    """Close an upstream async iterator safely even inside a cancelled task."""
    aclose = getattr(stream_iter, "aclose", None)
    if aclose is not None:
        with anyio.CancelScope(shield=True):
            await aclose()


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    http_request: Request,
    provider: Annotated[Provider, Depends(get_provider)],
) -> ChatCompletionResponse | StreamingResponse:
    """Forward non-streaming or SSE streaming chat completion requests."""
    start = time.perf_counter()
    request_id = http_request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]

    if not request.stream:
        try:
            response = await provider.chat(request)
        except ProviderError as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            logger.warning(
                "request_id=%s provider=%s status=%d latency_ms=%.2f",
                request_id,
                provider.name,
                exc.status_code,
                latency_ms,
            )
            raise

        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "request_id=%s provider=%s status=%d latency_ms=%.2f",
            request_id,
            provider.name,
            200,
            latency_ms,
        )
        return response

    # WHY prime the stream before returning StreamingResponse:
    # Calling anext() runs the upstream HTTP POST and checks the status code
    # before SSE headers are sent, so pre-stream errors (401, 429, 5xx) still
    # return normal OpenAI-style JSON errors via ProviderError.
    stream_iter = provider.stream_chat(request)
    try:
        first_chunk: str | None = await anext(stream_iter)
    except StopAsyncIteration:
        first_chunk = None
    except ProviderError as exc:
        await _close_stream(stream_iter)
        latency_ms = (time.perf_counter() - start) * 1000
        logger.warning(
            "request_id=%s provider=%s status=%d latency_ms=%.2f",
            request_id,
            provider.name,
            exc.status_code,
            latency_ms,
        )
        raise

    time_to_first_chunk_ms = (time.perf_counter() - start) * 1000

    async def event_stream() -> AsyncIterator[str]:
        completed = False
        try:
            if await http_request.is_disconnected():
                return
            if first_chunk is not None:
                yield first_chunk
            async for chunk in stream_iter:
                if await http_request.is_disconnected():
                    return
                yield chunk
            completed = True
        finally:
            await _close_stream(stream_iter)
            latency_ms = (time.perf_counter() - start) * 1000
            if completed:
                logger.info(
                    "request_id=%s provider=%s status=%d latency_ms=%.2f "
                    "time_to_first_chunk_ms=%.2f",
                    request_id,
                    provider.name,
                    200,
                    latency_ms,
                    time_to_first_chunk_ms,
                )
            else:
                logger.info(
                    "request_id=%s provider=%s status=%d latency_ms=%.2f "
                    "time_to_first_chunk_ms=%.2f client_disconnected=true",
                    request_id,
                    provider.name,
                    200,
                    latency_ms,
                    time_to_first_chunk_ms,
                )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
