from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
import io
import json
import logging
import time
import uuid

import httpx
import pytest

from app.logging_config import JsonFormatter, RequestIdFilter, redact_secrets
from app.main import app, get_router
from app.providers.base import Provider, ProviderError
from app.router import Router
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChatUsage,
)


pytestmark = pytest.mark.usefixtures("bypass_v1_auth")


def _ok_response(content: str = "Model reply") -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-log-test",
        object="chat.completion",
        created=int(time.time()),
        model="gemini-3.5-flash-lite",
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage=ChatUsage(prompt_tokens=11, completion_tokens=7, total_tokens=18),
    )


class _FakeProvider(Provider):
    def __init__(
        self,
        name: str,
        outcomes: list[ChatCompletionResponse | ProviderError] | None = None,
        stream_chunks: list[str] | None = None,
    ) -> None:
        self.name = name
        self._outcomes = list(outcomes or [_ok_response()])
        self._stream_chunks = stream_chunks or [
            'data: {"choices":[{"index":0,"delta":{"content":"Secret output token"}}]}\n\n',
            "data: [DONE]\n\n",
        ]

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        outcome = self._outcomes.pop(0) if len(self._outcomes) > 1 else self._outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        for chunk in self._stream_chunks:
            yield chunk


@contextmanager
def _capture_json_logs(level: int = logging.INFO) -> Iterator[io.StringIO]:
    """Attach a temporary JsonFormatter StreamHandler to llm_gateway."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(level)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RequestIdFilter())

    gateway_logger = logging.getLogger("llm_gateway")
    prev_level = gateway_logger.level
    gateway_logger.setLevel(level)
    gateway_logger.addHandler(handler)
    try:
        yield stream
    finally:
        gateway_logger.removeHandler(handler)
        gateway_logger.setLevel(prev_level)


def _parse_json_lines(stream: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]


async def _post_chat(
    router: Router,
    *,
    stream: bool = False,
    headers: dict[str, str] | None = None,
    content: str = "Private user prompt text",
) -> httpx.Response:
    app.dependency_overrides[get_router] = lambda: router
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            return await client.post(
                "/v1/chat/completions",
                headers=headers or {},
                json={
                    "model": "gemini-3.5-flash-lite",
                    "messages": [{"role": "user", "content": content}],
                    "stream": stream,
                },
            )
    finally:
        app.dependency_overrides.pop(get_router, None)


async def test_request_id_generated_echoed_and_replaced() -> None:
    router = Router(providers={"gemini": _FakeProvider("gemini")})

    # 1. Missing X-Request-ID -> generated UUID
    resp_missing = await _post_chat(router)
    generated_id = resp_missing.headers.get("x-request-id")
    assert generated_id is not None
    assert str(uuid.UUID(generated_id)) == generated_id

    # 2. Valid X-Request-ID -> echoed unchanged
    valid_id = "req_abc-123_XYZ"
    resp_valid = await _post_chat(router, headers={"X-Request-ID": valid_id})
    assert resp_valid.headers["x-request-id"] == valid_id

    # 3. Invalid characters -> replaced with UUID
    resp_invalid = await _post_chat(router, headers={"X-Request-ID": "bad id/with spaces!"})
    replaced_id = resp_invalid.headers["x-request-id"]
    assert replaced_id != "bad id/with spaces!"
    assert str(uuid.UUID(replaced_id)) == replaced_id

    # 4. Too long (>64 chars) -> replaced with UUID
    too_long = "a" * 65
    resp_long = await _post_chat(router, headers={"X-Request-ID": too_long})
    replaced_long = resp_long.headers["x-request-id"]
    assert replaced_long != too_long
    assert str(uuid.UUID(replaced_long)) == replaced_long


async def test_x_request_id_header_on_error_and_streaming_responses() -> None:
    # Error (503)
    failing_router = Router(
        providers={
            "gemini": _FakeProvider(
                "gemini",
                [ProviderError(502, "down", "api_error", retryable=False)],
            )
        },
        max_retries=0,
    )
    err_resp = await _post_chat(
        failing_router, headers={"X-Request-ID": "req-err-503"}
    )
    assert err_resp.status_code == 503
    assert err_resp.headers["x-request-id"] == "req-err-503"

    # Streaming (200 SSE)
    ok_router = Router(providers={"gemini": _FakeProvider("gemini")})
    stream_resp = await _post_chat(
        ok_router, stream=True, headers={"X-Request-ID": "req-stream-200"}
    )
    assert stream_resp.status_code == 200
    assert stream_resp.headers["x-request-id"] == "req-stream-200"


async def test_summary_log_contains_all_expected_fields_non_streaming_and_streaming() -> None:
    router = Router(providers={"gemini": _FakeProvider("gemini")})

    with _capture_json_logs() as stream:
        resp_sync = await _post_chat(router, headers={"X-Request-ID": "req-sync-1"})
        resp_stream = await _post_chat(
            router, stream=True, headers={"X-Request-ID": "req-sse-1"}
        )

    assert resp_sync.status_code == 200
    assert resp_stream.status_code == 200

    records = _parse_json_lines(stream)
    summaries = {
        rec["request_id"]: rec
        for rec in records
        if rec.get("event") == "request_completed"
    }

    sync_log = summaries["req-sync-1"]
    assert sync_log["level"] == "INFO"
    assert sync_log["logger"] == "llm_gateway"
    assert sync_log["timestamp"].endswith("+00:00")
    assert sync_log["method"] == "POST"
    assert sync_log["path"] == "/v1/chat/completions"
    assert sync_log["status"] == 200
    assert sync_log["provider_used"] == "gemini"
    assert sync_log["fallback_used"] is False
    assert sync_log["attempts"] == 1
    assert isinstance(sync_log["latency_ms"], float)
    assert sync_log["prompt_tokens"] == 11
    assert sync_log["completion_tokens"] == 7
    assert sync_log["total_tokens"] == 18
    assert sync_log["stream"] is False
    assert "time_to_first_chunk_ms" not in sync_log

    sse_log = summaries["req-sse-1"]
    assert sse_log["stream"] is True
    assert sse_log["provider_used"] == "gemini"
    assert sse_log["fallback_used"] is False
    assert sse_log["prompt_tokens"] == 6
    assert sse_log["completion_tokens"] == 5
    assert sse_log["total_tokens"] == 11
    assert sse_log["usage_source"] == "estimated"
    assert isinstance(sse_log["time_to_first_chunk_ms"], float)


async def test_fallback_logs_fallback_used_and_shared_request_id() -> None:
    err_502 = ProviderError(502, "upstream fail", "api_error", retryable=True)
    gemini = _FakeProvider("gemini", [err_502])
    ollama = _FakeProvider("ollama", [_ok_response("Fallback reply")])

    async def fake_sleep(delay: float) -> None:
        return None

    router = Router(
        providers={"gemini": gemini, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        max_retries=1,
        cb_failure_threshold=2,
        sleep=fake_sleep,
    )

    with _capture_json_logs() as stream:
        response = await _post_chat(router, headers={"X-Request-ID": "req-fb-42"})

    assert response.status_code == 200
    records = _parse_json_lines(stream)
    assert len(records) >= 4  # 2 gemini attempts + circuit_state_changed + ollama + summary
    assert all(rec["request_id"] == "req-fb-42" for rec in records)

    events = [rec.get("event") for rec in records]
    assert "provider_attempt" in events
    assert "circuit_state_changed" in events
    assert "request_completed" in events

    summary = next(rec for rec in records if rec.get("event") == "request_completed")
    assert summary["fallback_used"] is True
    assert summary["provider_used"] == "ollama"
    assert summary["attempts"] == 3

    cb_event = next(rec for rec in records if rec.get("event") == "circuit_state_changed")
    assert cb_event["level"] == "WARNING"
    assert cb_event["provider"] == "gemini"
    assert cb_event["old_state"] == "CLOSED"
    assert cb_event["new_state"] == "OPEN"


async def test_secrets_and_message_contents_never_appear_in_logs() -> None:
    router = Router(providers={"gemini": _FakeProvider("gemini", [_ok_response("Top secret answer")])})
    secret_auth = "Bearer sk-live-secret-token-999"
    secret_aiza = "AIzaSyDummySecretKey123456"
    secret_prompt = f"My secret prompt with {secret_aiza} and sk-another-key"

    with _capture_json_logs() as stream:
        response = await _post_chat(
            router,
            headers={
                "Authorization": secret_auth,
                "X-Request-ID": "req-privacy-1",
            },
            content=secret_prompt,
        )

    assert response.status_code == 200
    raw_logs = stream.getvalue()
    assert "sk-live-secret-token-999" not in raw_logs
    assert "AIzaSyDummySecretKey123456" not in raw_logs
    assert "sk-another-key" not in raw_logs
    assert "Bearer " not in raw_logs
    assert "My secret prompt" not in raw_logs
    assert "Top secret answer" not in raw_logs


def test_redact_secrets_safety_net() -> None:
    sample = "Failed auth Bearer secret_abc gw_secretToken123 sk-proj-12345 AIzaSy987654"
    redacted = redact_secrets(sample)
    assert "secret_abc" not in redacted
    assert "gw_secretToken123" not in redacted
    assert "sk-proj-12345" not in redacted
    assert "AIzaSy987654" not in redacted
    assert redacted.count("[REDACTED]") == 4


async def test_health_endpoint_logs_at_debug_only() -> None:
    with _capture_json_logs(level=logging.INFO) as info_stream:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            resp = await client.get("/health")
    assert resp.status_code == 200
    assert "x-request-id" in resp.headers
    assert info_stream.getvalue() == ""

    with _capture_json_logs(level=logging.DEBUG) as debug_stream:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            resp2 = await client.get("/health")
    assert resp2.status_code == 200
    records = _parse_json_lines(debug_stream)
    assert len(records) == 1
    assert records[0]["level"] == "DEBUG"
    assert records[0]["path"] == "/health"
