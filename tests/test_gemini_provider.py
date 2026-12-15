import asyncio
from collections.abc import AsyncIterator, Callable
import json
import logging

import anyio

from fastapi.testclient import TestClient
import httpx
from pydantic import SecretStr, ValidationError
import pytest

from app.config import Settings
from app.main import app, get_router
from app.providers.base import Provider, ProviderError
from app.providers.gemini_provider import GeminiProvider
from app.router import Router
from app.schemas import ChatCompletionRequest, ChatCompletionResponse


pytestmark = pytest.mark.usefixtures("bypass_v1_auth")


def _sample_chat_response(model: str = "gemini-3.5-flash-lite") -> dict:
    return {
        "id": "chatcmpl-test123",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from Gemini!"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 5,
            "total_tokens": 17,
        },
    }


def _make_request(**overrides: object) -> ChatCompletionRequest:
    data: dict = {
        "model": "gemini-3.5-flash-lite",
        "messages": [{"role": "user", "content": "Say hi"}],
    }
    data.update(overrides)
    return ChatCompletionRequest(**data)


class _StubProvider(Provider):
    """Minimal fake provider for testing FastAPI DI and error handling."""

    name = "stub-provider"

    def __init__(
        self,
        response: ChatCompletionResponse | None = None,
        error: ProviderError | None = None,
    ) -> None:
        self._response = response
        self._error = error

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        if self._error is not None:
            raise self._error
        assert self._response is not None
        return self._response

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        if self._error is not None:
            raise self._error
        yield 'data: {"choices": [{"index": 0, "delta": {"content": "ok"}}]}\n\n'
        yield "data: [DONE]\n\n"


class _MockSSEStream(httpx.AsyncByteStream):
    """Fake upstream SSE byte stream supporting mid-stream errors and close tracking."""

    def __init__(
        self,
        chunks: list[bytes],
        fail_after: int | None = None,
        error: Exception | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self._chunks = chunks
        self._fail_after = fail_after
        self._error = error
        self._on_close = on_close

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for idx, chunk in enumerate(self._chunks):
            if self._fail_after is not None and idx >= self._fail_after:
                assert self._error is not None
                raise self._error
            yield chunk
        if self._fail_after is not None and self._fail_after >= len(self._chunks):
            assert self._error is not None
            raise self._error

    async def aclose(self) -> None:
        if self._on_close is not None:
            self._on_close()


async def _post_with_mock_upstream(
    handler: Callable[[httpx.Request], httpx.Response],
    api_key: str = "aq-test-key",
    stream: bool = False,
) -> httpx.Response:
    """Send POST /v1/chat/completions through the app using an httpx MockTransport."""
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as upstream_client:
        provider = GeminiProvider(
            client=upstream_client,
            api_key=SecretStr(api_key),
        )
        router = Router(providers={"gemini": provider}, max_retries=0)
        app.dependency_overrides[get_router] = lambda: router
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as api_client:
                return await api_client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [{"role": "user", "content": "Hi"}],
                        "stream": stream,
                    },
                )
        finally:
            app.dependency_overrides.pop(get_router, None)


def test_settings_requires_gemini_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_defaults_to_gemini_endpoint_and_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    monkeypatch.delenv("DEFAULT_MODEL", raising=False)
    cfg = Settings(_env_file=None)
    assert (
        cfg.gemini_base_url
        == "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    assert cfg.default_model == "gemini-3.5-flash-lite"


def test_lifespan_configures_shared_http_client_timeouts() -> None:
    with TestClient(app) as client:
        http_client: httpx.AsyncClient = client.app.state.http_client
        assert http_client.timeout.connect == 5.0
        assert http_client.timeout.read == 60.0
        assert not http_client.is_closed
    assert http_client.is_closed


def test_gateway_success_with_fake_provider(caplog: pytest.LogCaptureFixture) -> None:
    fake_response = ChatCompletionResponse.model_validate(_sample_chat_response())
    stub = _StubProvider(response=fake_response)
    app.dependency_overrides[get_router] = lambda: Router(
        providers={"stub-provider": stub}
    )

    try:
        with caplog.at_level(logging.INFO, logger="llm_gateway"):
            with TestClient(app) as client:
                response = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gemini-3.5-flash-lite",
                        "messages": [{"role": "user", "content": "Secret user prompt"}],
                    },
                )
    finally:
        app.dependency_overrides.pop(get_router, None)

    assert response.status_code == 200
    assert response.headers["x-gateway-provider-used"] == "stub-provider"
    assert response.headers["x-gateway-fallback"] == "false"
    body = response.json()
    assert body["id"] == "chatcmpl-test123"
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "Hello from Gemini!"

    # Verify safe request logging (provider, status, latency_ms; no message content)
    assert "provider=stub-provider" in caplog.text
    assert "provider_used=stub-provider" in caplog.text
    assert "status=200" in caplog.text
    assert "latency_ms=" in caplog.text
    assert "Secret user prompt" not in caplog.text


async def test_gateway_logs_gemini_provider_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_sample_chat_response())

    with caplog.at_level(logging.INFO, logger="llm_gateway"):
        response = await _post_with_mock_upstream(handler)

    assert response.status_code == 200
    assert "provider=gemini" in caplog.text
    assert "status=200" in caplog.text


async def test_streaming_success_emits_chunks_in_order_and_headers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured: dict = {}
    upstream_events = [
        b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Hello"}}]}\n\n',
        b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":" world"}}]}\n\n',
        b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"!"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, stream=_MockSSEStream(upstream_events))

    with caplog.at_level(logging.INFO, logger="llm_gateway"):
        response = await _post_with_mock_upstream(handler, stream=True)

    assert response.status_code == 200
    assert captured["body"]["stream"] is True
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"

    data_lines = [
        line for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert data_lines == [
        'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Hello"}}]}',
        'data: {"id":"c1","choices":[{"index":0,"delta":{"content":" world"}}]}',
        'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"!"}}]}',
        "data: [DONE]",
    ]
    assert "provider=gemini" in caplog.text
    assert "status=200" in caplog.text
    assert "latency_ms=" in caplog.text
    assert "time_to_first_chunk_ms=" in caplog.text


async def test_streaming_prestream_401_raises_provider_error_and_hides_key() -> None:
    secret_key = "aq-secret-key-999"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": f"Bad key {secret_key}"}},
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(client=client, api_key=SecretStr(secret_key))
        with pytest.raises(ProviderError) as exc_info:
            await anext(provider.stream_chat(_make_request(stream=True)))

    assert exc_info.value.status_code == 502
    assert exc_info.value.message == "Upstream authentication failed"
    assert exc_info.value.retryable is False
    assert secret_key not in exc_info.value.message

    response = await _post_with_mock_upstream(handler, api_key=secret_key, stream=True)
    assert response.status_code == 503
    assert response.headers["content-type"].startswith("application/json")
    assert secret_key not in response.text


async def test_streaming_prestream_429_raises_provider_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "3"},
            json={
                "error": {
                    "message": "Quota exceeded",
                    "type": "rate_limit_error",
                    "code": "rate_limit_exceeded",
                }
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(client=client, api_key=SecretStr("aq-test"))
        with pytest.raises(ProviderError) as exc_info:
            await anext(provider.stream_chat(_make_request(stream=True)))

    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is True
    assert exc_info.value.retry_after == 3.0


async def test_streaming_midstream_failure_sends_error_chunk_and_done() -> None:
    upstream_events = [
        b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Part 1"}}]}\n\n',
        b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Part 2"}}]}\n\n',
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_MockSSEStream(
                upstream_events,
                fail_after=1,
                error=httpx.ReadError("upstream secret socket detail"),
            ),
        )

    response = await _post_with_mock_upstream(handler, stream=True)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    data_lines = [
        line for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert data_lines == [
        'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"Part 1"}}]}',
        'data: {"error": {"message": "stream interrupted", "type": "upstream_error", "code": "stream_interrupted"}}',
        "data: [DONE]",
    ]
    assert "upstream secret socket detail" not in response.text


async def test_streaming_client_disconnect_closes_upstream_and_logs_request_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    closed = False
    first_chunk_sent = anyio.Event()

    class _SlowSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"chunk1"}}]}\n\n'
            await anyio.sleep(5)
            yield b"data: [DONE]\n\n"

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, stream=_SlowSSEStream())
    )
    body_bytes = json.dumps(
        {"messages": [{"role": "user", "content": "Hi"}], "stream": True}
    ).encode()
    received_body = False

    async def receive() -> dict:
        nonlocal received_body
        if not received_body:
            received_body = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        await first_chunk_sent.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        if message["type"] == "http.response.body" and message.get("body"):
            first_chunk_sent.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"x-request-id", b"req-disconnect-1"),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
        "state": {},
    }

    async with httpx.AsyncClient(transport=transport) as upstream_client:
        provider = GeminiProvider(client=upstream_client, api_key=SecretStr("aq-test"))
        app.dependency_overrides[get_router] = lambda: Router(
            providers={"gemini": provider}, max_retries=0
        )
        try:
            with caplog.at_level(logging.INFO, logger="llm_gateway"):
                await asyncio.wait_for(app(scope, receive, send), timeout=1.0)
        finally:
            app.dependency_overrides.pop(get_router, None)

    assert closed is True
    assert "request_id=req-disconnect-1" in caplog.text
    assert "client_disconnected=true" in caplog.text


async def test_gemini_provider_forwards_fields_and_default_model() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_sample_chat_response("gemini-3.5-flash-lite"))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(
            client=client,
            api_key=SecretStr("aq-secret-value"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            default_model="gemini-3.5-flash-lite",
        )
        result = await provider.chat(
            _make_request(
                model="",
                temperature=0.3,
                max_tokens=150,
                top_p=0.9,
                presence_penalty=0.5,
            )
        )

    assert (
        captured["url"]
        == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    assert captured["auth"] == "Bearer aq-secret-value"
    assert captured["body"]["model"] == "gemini-3.5-flash-lite"
    assert captured["body"]["temperature"] == 0.3
    assert captured["body"]["max_tokens"] == 150
    assert captured["body"]["top_p"] == 0.9
    assert captured["body"]["presence_penalty"] == 0.5
    assert result.choices[0].message.content == "Hello from Gemini!"


async def test_gemini_provider_401_hides_upstream_message_and_key() -> None:
    secret_key = "aq-super-secret-12345"
    upstream_leak = f"Incorrect API key provided: {secret_key}"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": upstream_leak, "type": "invalid_request_error"}},
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(client=client, api_key=SecretStr(secret_key))
        with pytest.raises(ProviderError) as exc_info:
            await provider.chat(_make_request())

    assert exc_info.value.status_code == 502
    assert exc_info.value.message == "Upstream authentication failed"
    assert exc_info.value.retryable is False
    assert secret_key not in exc_info.value.message
    assert upstream_leak not in exc_info.value.message


async def test_gemini_provider_429_maps_rate_limit_and_quota() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "2.5"},
            json={
                "error": {
                    "message": "Rate limit reached for requests",
                    "type": "rate_limit_error",
                    "code": "rate_limit_exceeded",
                }
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(client=client, api_key=SecretStr("aq-test"))
        with pytest.raises(ProviderError) as exc_info:
            await provider.chat(_make_request())

    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is True
    assert exc_info.value.retry_after == 2.5

    def quota_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={
                "error": {
                    "message": "You exceeded your current quota",
                    "type": "insufficient_quota",
                    "code": "insufficient_quota",
                }
            },
        )

    transport_quota = httpx.MockTransport(quota_handler)
    async with httpx.AsyncClient(transport=transport_quota) as client:
        provider = GeminiProvider(client=client, api_key=SecretStr("aq-test"))
        with pytest.raises(ProviderError) as quota_exc:
            await provider.chat(_make_request())

    assert quota_exc.value.status_code == 429
    assert quota_exc.value.retryable is False
    assert quota_exc.value.code == "insufficient_quota"


async def test_gemini_provider_500_maps_to_502_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "Internal failure"}})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(client=client, api_key=SecretStr("aq-test"))
        with pytest.raises(ProviderError) as exc_info:
            await provider.chat(_make_request())

    assert exc_info.value.status_code == 502
    assert exc_info.value.retryable is True


async def test_gemini_provider_timeout_maps_to_504_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out waiting for upstream")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(client=client, api_key=SecretStr("aq-test"))
        with pytest.raises(ProviderError) as exc_info:
            await provider.chat(_make_request())

    assert exc_info.value.status_code == 504
    assert exc_info.value.retryable is True


async def test_gemini_provider_connection_error_returns_502() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("DNS resolution failed")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(client=client, api_key=SecretStr("aq-test"))
        with pytest.raises(ProviderError) as exc_info:
            await provider.chat(_make_request())

    assert exc_info.value.status_code == 502
    assert exc_info.value.retryable is True


async def test_gemini_provider_400_passes_upstream_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Invalid value for temperature",
                    "type": "invalid_request_error",
                    "code": "invalid_value",
                }
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(client=client, api_key=SecretStr("aq-test"))
        with pytest.raises(ProviderError) as exc_info:
            await provider.chat(_make_request())

    assert exc_info.value.status_code == 400
    assert exc_info.value.message == "Invalid value for temperature"
    assert exc_info.value.retryable is False


async def test_gemini_provider_list_wrapped_404_passes_upstream_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json=[
                {
                    "error": {
                        "code": 404,
                        "message": "models/gemini-3.5-flash-lite is not found",
                        "status": "NOT_FOUND",
                    }
                }
            ],
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(client=client, api_key=SecretStr("aq-test"))
        with pytest.raises(ProviderError) as exc_info:
            await provider.chat(_make_request())

    assert exc_info.value.status_code == 404
    assert exc_info.value.message == "models/gemini-3.5-flash-lite is not found"
    assert exc_info.value.code == "404"
    assert exc_info.value.retryable is False
