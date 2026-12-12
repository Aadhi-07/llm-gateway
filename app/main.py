from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import time
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response
import httpx

from app.config import settings
from app.providers.base import Provider, ProviderError
from app.providers.gemini_provider import GeminiProvider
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
    """Resolve the active LLM provider for a request.

    WHY FastAPI Depends():
    Injecting the provider through Depends() lets tests swap in a fake
    provider via app.dependency_overrides without real network calls.
    """
    return GeminiProvider(
        client=request.app.state.http_client,
        api_key=settings.gemini_api_key,
        base_url=settings.gemini_base_url,
        default_model=settings.default_model,
    )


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
    provider: Annotated[Provider, Depends(get_provider)],
) -> ChatCompletionResponse:
    """Forward non-streaming chat completion requests to the configured provider."""
    start = time.perf_counter()

    if request.stream:
        latency_ms = (time.perf_counter() - start) * 1000
        logger.warning(
            "provider=%s status=%d latency_ms=%.2f",
            provider.name,
            400,
            latency_ms,
        )
        raise ProviderError(
            status_code=400,
            message="streaming not implemented yet",
            error_type="invalid_request_error",
            retryable=False,
            code="streaming_not_supported",
        )

    try:
        response = await provider.chat(request)
    except ProviderError as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        logger.warning(
            "provider=%s status=%d latency_ms=%.2f",
            provider.name,
            exc.status_code,
            latency_ms,
        )
        raise

    latency_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "provider=%s status=%d latency_ms=%.2f",
        provider.name,
        200,
        latency_ms,
    )
    return response
