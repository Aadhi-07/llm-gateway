from collections.abc import Callable
import json
import logging

from fastapi.testclient import TestClient
import httpx
from pydantic import SecretStr, ValidationError
import pytest

from app.config import Settings
from app.main import app, get_provider
from app.providers.base import Provider, ProviderError
from app.providers.gemini_provider import GeminiProvider
from app.schemas import ChatCompletionRequest, ChatCompletionResponse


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


async def _post_with_mock_upstream(
    handler: Callable[[httpx.Request], httpx.Response],
    api_key: str = "aq-test-key",
) -> httpx.Response:
    """Send POST /v1/chat/completions through the app using an httpx MockTransport."""
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as upstream_client:
        provider = GeminiProvider(
            client=upstream_client,
            api_key=SecretStr(api_key),
        )
        app.dependency_overrides[get_provider] = lambda: provider
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as api_client:
                return await api_client.post(
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "Hi"}]},
                )
        finally:
            app.dependency_overrides.clear()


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
    app.dependency_overrides[get_provider] = lambda: _StubProvider(response=fake_response)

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
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == "chatcmpl-test123"
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "Hello from Gemini!"

    # Verify safe request logging (provider, status, latency_ms; no message content)
    assert "provider=stub-provider" in caplog.text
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


def test_gateway_stream_true_returns_400() -> None:
    app.dependency_overrides[get_provider] = lambda: _StubProvider(
        response=ChatCompletionResponse.model_validate(_sample_chat_response())
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "model": "gemini-3.5-flash-lite",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "stream": True,
                },
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 400
    assert response.json() == {
        "error": {
            "message": "streaming not implemented yet",
            "type": "invalid_request_error",
            "code": "streaming_not_supported",
        }
    }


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

    response = await _post_with_mock_upstream(handler, api_key=secret_key)

    assert response.status_code == 502
    data = response.json()
    assert data["error"]["message"] == "Upstream authentication failed"
    assert secret_key not in response.text
    assert upstream_leak not in response.text


async def test_gemini_provider_429_returns_429_openai_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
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

    response = await _post_with_mock_upstream(handler)
    assert response.status_code == 429
    assert response.json() == {
        "error": {
            "message": "Rate limit reached for requests",
            "type": "rate_limit_error",
            "code": "rate_limit_exceeded",
        }
    }


async def test_gemini_provider_500_returns_502() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "Internal failure"}})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(client=client, api_key=SecretStr("aq-test"))
        with pytest.raises(ProviderError) as exc_info:
            await provider.chat(_make_request())

    assert exc_info.value.status_code == 502
    assert exc_info.value.retryable is True

    response = await _post_with_mock_upstream(handler)
    assert response.status_code == 502
    assert "error" in response.json()


async def test_gemini_provider_timeout_returns_504() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out waiting for upstream")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GeminiProvider(client=client, api_key=SecretStr("aq-test"))
        with pytest.raises(ProviderError) as exc_info:
            await provider.chat(_make_request())

    assert exc_info.value.status_code == 504
    assert exc_info.value.retryable is True

    response = await _post_with_mock_upstream(handler)
    assert response.status_code == 504
    assert response.json()["error"]["type"] == "timeout_error"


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

    response = await _post_with_mock_upstream(handler)
    assert response.status_code == 400
    assert response.json() == {
        "error": {
            "message": "Invalid value for temperature",
            "type": "invalid_request_error",
            "code": "invalid_value",
        }
    }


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

    response = await _post_with_mock_upstream(handler)
    assert response.status_code == 404
    assert response.json() == {
        "error": {
            "message": "models/gemini-3.5-flash-lite is not found",
            "type": "NOT_FOUND",
            "code": "404",
        }
    }
