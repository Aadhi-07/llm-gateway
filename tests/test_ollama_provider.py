from collections.abc import AsyncIterator, Callable
import json
import logging

from fastapi.testclient import TestClient
import httpx
import pytest

from app.config import Settings
from app.main import app, get_router
from app.providers.base import ProviderError
from app.providers.gemini_provider import GeminiProvider
from app.providers.ollama import (
    OllamaProvider,
    from_ollama_response,
    from_ollama_stream_chunk,
    to_ollama_request,
)
from app.providers.registry import build_provider_registry
from app.router import Router
from app.schemas import ChatCompletionRequest


pytestmark = pytest.mark.usefixtures("bypass_v1_auth")


def _sample_ollama_response(model: str = "llama3.2:1b") -> dict:
    return {
        "model": model,
        "created_at": "2026-12-12T09:50:00Z",
        "message": {"role": "assistant", "content": "Hello from Ollama!"},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 14,
        "eval_count": 6,
    }


class _MockNDJSONStream(httpx.AsyncByteStream):
    """Fake Ollama NDJSON byte stream for testing streaming translation."""

    def __init__(
        self,
        lines: list[bytes],
        fail_after: int | None = None,
        error: Exception | None = None,
    ) -> None:
        self._lines = lines
        self._fail_after = fail_after
        self._error = error

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for idx, line in enumerate(self._lines):
            if self._fail_after is not None and idx >= self._fail_after:
                assert self._error is not None
                raise self._error
            yield line


async def _post_via_registry(
    handler: Callable[[httpx.Request], httpx.Response],
    provider_header: str | None = "ollama",
    stream: bool = False,
    model: str = "gemini-3.5-flash-lite",
) -> httpx.Response:
    """Send POST /v1/chat/completions through Router + header pinning."""
    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as upstream_client:
        providers = {
            "ollama": OllamaProvider(
                client=upstream_client,
                base_url="http://localhost:11434",
                model="llama3.2:1b",
            ),
            "gemini": GeminiProvider(
                client=upstream_client,
                api_key=Settings().gemini_api_key,
            ),
        }
        router = Router(
            providers=providers,
            provider_order=["gemini", "ollama"],
            max_retries=0,
        )
        app.dependency_overrides[get_router] = lambda: router
        headers = {}
        if provider_header is not None:
            headers["X-Gateway-Provider"] = provider_header
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as api_client:
                return await api_client.post(
                    "/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": "Hi"}],
                        "stream": stream,
                    },
                )
        finally:
            app.dependency_overrides.pop(get_router, None)


def test_to_ollama_request_maps_fields_and_overrides_model() -> None:
    req = ChatCompletionRequest(
        model="gemini-3.5-flash-lite",
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"},
        ],
        temperature=0.4,
        max_tokens=128,
        top_p=0.85,
    )
    payload = to_ollama_request(req, model="llama3.2:1b", stream=False)

    assert payload == {
        "model": "llama3.2:1b",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"},
        ],
        "stream": False,
        "options": {
            "temperature": 0.4,
            "num_predict": 128,
            "top_p": 0.85,
        },
    }


def test_from_ollama_response_maps_openai_shape_and_usage() -> None:
    resp = from_ollama_response(_sample_ollama_response(), fallback_model="llama3.2:1b")

    assert resp.id.startswith("chatcmpl-")
    assert resp.object == "chat.completion"
    assert isinstance(resp.created, int)
    assert resp.model == "llama3.2:1b"
    assert len(resp.choices) == 1
    assert resp.choices[0].message.role == "assistant"
    assert resp.choices[0].message.content == "Hello from Ollama!"
    assert resp.choices[0].finish_reason == "stop"
    assert resp.usage is not None
    assert resp.usage.prompt_tokens == 14
    assert resp.usage.completion_tokens == 6
    assert resp.usage.total_tokens == 20


def test_from_ollama_stream_chunk_maps_delta_and_final_stop() -> None:
    content_events = from_ollama_stream_chunk(
        {"model": "llama3.2:1b", "message": {"content": "Hi"}, "done": False},
        chunk_id="chatcmpl-1",
        created=1700000000,
        fallback_model="llama3.2:1b",
        include_role=True,
    )
    assert len(content_events) == 1
    assert content_events[0].startswith("data: ") and content_events[0].endswith("\n\n")
    parsed_content = json.loads(content_events[0][len("data: ") :])
    assert parsed_content["object"] == "chat.completion.chunk"
    assert parsed_content["choices"][0]["delta"] == {
        "role": "assistant",
        "content": "Hi",
    }
    assert parsed_content["choices"][0]["finish_reason"] is None

    done_events = from_ollama_stream_chunk(
        {"model": "llama3.2:1b", "message": {"content": ""}, "done": True},
        chunk_id="chatcmpl-1",
        created=1700000000,
        fallback_model="llama3.2:1b",
    )
    assert len(done_events) == 1
    parsed_done = json.loads(done_events[0][len("data: ") :])
    assert parsed_done["choices"][0]["delta"] == {}
    assert parsed_done["choices"][0]["finish_reason"] == "stop"


async def test_registry_builds_both_providers_sharing_client() -> None:
    cfg = Settings(_env_file=None)
    async with httpx.AsyncClient() as shared_client:
        registry = build_provider_registry(shared_client, cfg)
        assert set(registry.keys()) == {"gemini", "ollama"}
        assert registry["gemini"].name == "gemini"
        assert registry["ollama"].name == "ollama"
        assert registry["gemini"]._client is shared_client  # type: ignore[attr-defined]
        assert registry["ollama"]._client is shared_client  # type: ignore[attr-defined]
        assert registry["ollama"]._timeout.read == 120.0  # type: ignore[attr-defined]


async def test_ollama_non_streaming_via_header_and_usage(
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_sample_ollama_response())

    with caplog.at_level(logging.INFO, logger="llm_gateway"):
        response = await _post_via_registry(
            handler, provider_header="ollama", stream=False, model="gemini-3.5-flash-lite"
        )

    assert response.status_code == 200
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["model"] == "llama3.2:1b"
    assert captured["body"]["stream"] is False

    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "llama3.2:1b"
    assert body["choices"][0]["message"]["content"] == "Hello from Ollama!"
    assert body["usage"] == {
        "prompt_tokens": 14,
        "completion_tokens": 6,
        "total_tokens": 20,
    }
    assert "provider=ollama" in caplog.text
    assert "status=200" in caplog.text


async def test_ollama_streaming_ndjson_to_sse(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ndjson_lines = [
        b'{"model":"llama3.2:1b","message":{"role":"assistant","content":"Hello"},"done":false}\n',
        b'{"model":"llama3.2:1b","message":{"role":"assistant","content":" world"},"done":false}\n',
        b'{"model":"llama3.2:1b","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}\n',
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_MockNDJSONStream(ndjson_lines))

    with caplog.at_level(logging.INFO, logger="llm_gateway"):
        response = await _post_via_registry(handler, provider_header="ollama", stream=True)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"

    data_lines = [
        line for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert data_lines[-1] == "data: [DONE]"
    chunks = [json.loads(line[len("data: ") :]) for line in data_lines[:-1]]
    assert chunks[0]["choices"][0]["delta"]["content"] == "Hello"
    assert chunks[1]["choices"][0]["delta"]["content"] == " world"
    assert chunks[2]["choices"][0]["finish_reason"] == "stop"
    assert "provider=ollama" in caplog.text
    assert "time_to_first_chunk_ms=" in caplog.text


async def test_ollama_connection_refused_maps_502_and_hides_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused to http://localhost:11434/api/chat")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = OllamaProvider(client=client)
        with pytest.raises(ProviderError) as exc_info:
            await provider.chat(ChatCompletionRequest(messages=[{"role": "user", "content": "Hi"}]))

    assert exc_info.value.status_code == 502
    assert exc_info.value.retryable is True
    assert "localhost:11434" not in exc_info.value.message
    assert "Connection refused" not in exc_info.value.message

    response = await _post_via_registry(handler, provider_header="ollama")
    assert response.status_code == 503
    assert "localhost:11434" not in response.text


async def test_ollama_timeout_and_404_error_mapping() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Read timed out at http://localhost:11434/api/chat")

    transport_timeout = httpx.MockTransport(timeout_handler)
    async with httpx.AsyncClient(transport=transport_timeout) as client:
        provider = OllamaProvider(client=client)
        with pytest.raises(ProviderError) as exc_info:
            await provider.chat(ChatCompletionRequest(messages=[{"role": "user", "content": "Hi"}]))
        assert exc_info.value.status_code == 504
        assert exc_info.value.retryable is True

    def not_found_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'llama3.2:1b' not found"})

    transport_404 = httpx.MockTransport(not_found_handler)
    async with httpx.AsyncClient(transport=transport_404) as client:
        provider = OllamaProvider(client=client)
        with pytest.raises(ProviderError) as exc_404:
            await provider.chat(ChatCompletionRequest(messages=[{"role": "user", "content": "Hi"}]))
        assert exc_404.value.status_code == 502
        assert exc_404.value.retryable is False
        assert exc_404.value.code == "upstream_model_not_found"
        assert "llama3.2:1b" not in exc_404.value.message


def test_unknown_gateway_provider_header_returns_400() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"X-Gateway-Provider": "anthropic"},
            json={"messages": [{"role": "user", "content": "Hi"}]},
        )

    assert response.status_code == 400
    assert response.json() == {
        "error": {
            "message": "Unknown provider: anthropic",
            "type": "invalid_request_error",
            "code": "unknown_provider",
        }
    }


async def test_missing_header_falls_back_to_default_provider() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-gem",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "gemini-3.5-flash-lite",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "From default"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    response = await _post_via_registry(handler, provider_header=None)
    assert response.status_code == 200
    assert captured["url"].endswith("/chat/completions")
    assert response.json()["choices"][0]["message"]["content"] == "From default"
