from collections.abc import AsyncIterator
import time
import uuid

from fastapi.testclient import TestClient
import pytest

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


pytestmark = pytest.mark.usefixtures("bypass_v1_auth")


class FakeEchoProvider(Provider):
    """Fake provider used in skeleton tests so no real HTTP calls happen."""

    name = "fake-echo"

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        last_user_message = request.messages[-1].content
        model = request.model or "gemini-3.5-flash-lite"
        reply_text = f"[mock] Echo from {model}: {last_user_message}"
        prompt_tokens = sum(len(m.content.split()) for m in request.messages)
        completion_tokens = len(reply_text.split())
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            object="chat.completion",
            created=int(time.time()),
            model=model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=reply_text),
                    finish_reason="stop",
                )
            ],
            usage=ChatUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        yield 'data: {"choices": [{"index": 0, "delta": {"content": "ok"}}]}\n\n'
        yield "data: [DONE]\n\n"


def test_root_returns_service_info() -> None:
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "service": "llm-gateway",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
    }


def test_favicon_returns_no_content() -> None:
    with TestClient(app) as client:
        response = client.get("/favicon.ico")
    assert response.status_code == 204
    assert response.content == b""


def test_health_returns_ok() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "llm-gateway",
    }


def test_chat_completions_mock_openai_format() -> None:
    app.dependency_overrides[get_router] = lambda: Router(
        providers={"fake-echo": FakeEchoProvider()}
    )
    try:
        with TestClient(app) as client:
            payload = {
                "model": "gemini-3.5-flash-lite",
                "messages": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "Hello gateway!"},
                ],
            }
            response = client.post("/v1/chat/completions", json=payload)
    finally:
        app.dependency_overrides.pop(get_router, None)

    assert response.status_code == 200

    data = response.json()
    assert data["id"].startswith("chatcmpl-")
    assert data["object"] == "chat.completion"
    assert isinstance(data["created"], int)
    assert data["model"] == "gemini-3.5-flash-lite"

    assert len(data["choices"]) == 1
    choice = data["choices"][0]
    assert choice["index"] == 0
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["role"] == "assistant"
    assert "Hello gateway!" in choice["message"]["content"]

    usage = data["usage"]
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_chat_completions_rejects_empty_messages() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"model": "gemini-3.5-flash-lite", "messages": []},
        )
    assert response.status_code == 422
