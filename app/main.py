from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import time
from typing import Annotated
import uuid

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx

from app.config import settings
from app.providers.base import ProviderError
from app.providers.registry import build_provider_registry
from app.router import Router, _MID_STREAM_ERROR_CHUNK, close_stream_safely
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
    return HealthResponse(status="ok", service=settings.app_name)


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    http_request: Request,
    http_response: Response,
    router: Annotated[Router, Depends(get_router)],
) -> ChatCompletionResponse | StreamingResponse:
    """Route non-streaming or SSE streaming chat completion requests."""
    start = time.perf_counter()
    request_id = http_request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    pinned_provider = (http_request.headers.get("X-Gateway-Provider") or "").strip() or None

    if not request.stream:
        try:
            chat_response, meta = await router.route_chat(
                request, pinned_provider=pinned_provider, request_id=request_id
            )
        except ProviderError as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            logger.warning(
                "request_id=%s provider_used=none fallback=false status=%d latency_ms=%.2f",
                request_id,
                exc.status_code,
                latency_ms,
            )
            raise

        http_response.headers["X-Gateway-Provider-Used"] = meta.provider_used
        http_response.headers["X-Gateway-Fallback"] = (
            "true" if meta.fallback_used else "false"
        )
        latency_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "request_id=%s provider_used=%s fallback=%s attempts=%d status=%d latency_ms=%.2f",
            request_id,
            meta.provider_used,
            str(meta.fallback_used).lower(),
            meta.attempts,
            200,
            latency_ms,
        )
        return chat_response

    try:
        opened = await router.open_stream(
            request, pinned_provider=pinned_provider, request_id=request_id
        )
    except ProviderError as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        logger.warning(
            "request_id=%s provider_used=none fallback=false status=%d latency_ms=%.2f",
            request_id,
            exc.status_code,
            latency_ms,
        )
        raise

    time_to_first_chunk_ms = (time.perf_counter() - start) * 1000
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
            latency_ms = (time.perf_counter() - start) * 1000
            if completed:
                logger.info(
                    "request_id=%s provider_used=%s fallback=%s attempts=%d "
                    "status=%d latency_ms=%.2f time_to_first_chunk_ms=%.2f",
                    request_id,
                    meta.provider_used,
                    str(meta.fallback_used).lower(),
                    meta.attempts,
                    200,
                    latency_ms,
                    time_to_first_chunk_ms,
                )
            else:
                logger.info(
                    "request_id=%s provider_used=%s fallback=%s attempts=%d "
                    "status=%d latency_ms=%.2f time_to_first_chunk_ms=%.2f "
                    "client_disconnected=true",
                    request_id,
                    meta.provider_used,
                    str(meta.fallback_used).lower(),
                    meta.attempts,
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
            "X-Gateway-Provider-Used": meta.provider_used,
            "X-Gateway-Fallback": "true" if meta.fallback_used else "false",
        },
    )
