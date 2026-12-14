from collections.abc import AsyncIterator
import logging
import time

from fastapi.testclient import TestClient
import httpx
from pydantic import SecretStr, ValidationError
import pytest

from app.config import Settings, settings
from app.main import app, get_router
from app.providers.base import Provider
from app.router import Router
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChatUsage,
)


def _ok_response() -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-auth-test",
        object="chat.completion",
        created=int(time.time()),
        model="gemini-3.5-flash-lite",
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content="Authorized!"),
                finish_reason="stop",
            )
        ],
        usage=ChatUsage(prompt_tokens=4, completion_tokens=1, total_tokens=5),
    )


class _FakeProvider(Provider):
    name = "gemini"

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return _ok_response()

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        yield 'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
        yield "data: [DONE]\n\n"


async def _post_chat(headers: dict[str, str] | None = None) -> httpx.Response:
    router = Router(providers={"gemini": _FakeProvider()})
    app.dependency_overrides[get_router] = lambda: router
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            return await client.post(
                "/v1/chat/completions",
                headers=headers or {},
                json={"messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        app.dependency_overrides.clear()


async def test_gateway_auth_missing_key_returns_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "gateway_api_key", SecretStr("shared-secret-key"))
    response = await _post_chat()

    assert response.status_code == 401
    assert "x-request-id" in response.headers
    assert response.json() == {
        "error": {
            "message": "Invalid or missing API key",
            "type": "authentication_error",
            "code": "invalid_api_key",
        }
    }


async def test_gateway_auth_wrong_key_returns_401_and_never_logs_secret(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(settings, "gateway_api_key", SecretStr("shared-secret-key"))
    wrong_key = "wrong-secret-xyz-999"

    with caplog.at_level(logging.INFO, logger="llm_gateway"):
        response = await _post_chat(headers={"Authorization": f"Bearer {wrong_key}"})

    assert response.status_code == 401
    assert wrong_key not in caplog.text
    assert "shared-secret-key" not in caplog.text


async def test_gateway_auth_correct_key_returns_200_and_never_logs_secret(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "shared-secret-key"
    monkeypatch.setattr(settings, "gateway_api_key", SecretStr(secret))

    with caplog.at_level(logging.INFO, logger="llm_gateway"):
        response = await _post_chat(headers={"Authorization": f"Bearer {secret}"})

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Authorized!"
    assert secret not in caplog.text
    assert "Authorization" not in caplog.text


async def test_health_and_root_stay_public_when_gateway_key_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "gateway_api_key", SecretStr("shared-secret-key"))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        health_resp = await client.get("/health")
        root_resp = await client.get("/")

    assert health_resp.status_code == 200
    assert root_resp.status_code == 200


def test_startup_logs_warning_when_gateway_key_unset(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(settings, "gateway_api_key", None)

    with caplog.at_level(logging.WARNING, logger="llm_gateway"):
        with TestClient(app):
            pass

    assert "GATEWAY_API_KEY is not set; /v1/* authentication is disabled" in caplog.text


def test_blank_gateway_api_key_normalizes_to_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GATEWAY_API_KEY", "   ")
    cfg = Settings(_env_file=None)
    assert cfg.gateway_api_key is None


def test_settings_refuses_to_start_when_gateway_key_required_and_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("REQUIRE_GATEWAY_API_KEY", "true")
    monkeypatch.delenv("GATEWAY_API_KEY", raising=False)
    with pytest.raises(ValidationError, match="GATEWAY_API_KEY is required"):
        Settings(_env_file=None)


def test_settings_refuses_to_start_when_gateway_key_required_and_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("REQUIRE_GATEWAY_API_KEY", "true")
    monkeypatch.setenv("GATEWAY_API_KEY", "   ")
    with pytest.raises(ValidationError, match="GATEWAY_API_KEY is required"):
        Settings(_env_file=None)


def test_settings_allows_startup_when_gateway_key_required_and_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("REQUIRE_GATEWAY_API_KEY", "true")
    monkeypatch.setenv("GATEWAY_API_KEY", "shared-secret-key")
    cfg = Settings(_env_file=None)
    assert cfg.require_gateway_api_key is True
    assert cfg.gateway_api_key is not None
    assert cfg.gateway_api_key.get_secret_value() == "shared-secret-key"


def test_lifespan_refuses_to_start_when_gateway_key_required_and_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "require_gateway_api_key", True)
    monkeypatch.setattr(settings, "gateway_api_key", None)

    with pytest.raises(RuntimeError, match="GATEWAY_API_KEY is required"):
        with TestClient(app):
            pass


def test_lifespan_starts_when_gateway_key_required_and_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "require_gateway_api_key", True)
    monkeypatch.setattr(settings, "gateway_api_key", SecretStr("shared-secret-key"))

    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
