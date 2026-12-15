from collections.abc import AsyncIterator, Callable
import logging
import time

import httpx
import pytest

from app.circuit_breaker import CircuitBreaker, CircuitState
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


def _ok_response(content: str, model: str = "test-model") -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-router-test",
        object="chat.completion",
        created=int(time.time()),
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage=ChatUsage(prompt_tokens=5, completion_tokens=3, total_tokens=8),
    )


class _FakeClock:
    """Deterministic monotonic clock for testing circuit breaker & budgets without sleeping."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _ScriptedProvider(Provider):
    """Fake provider whose responses/errors per call are scripted in a queue."""

    def __init__(
        self,
        name: str,
        chat_outcomes: list[ChatCompletionResponse | ProviderError] | None = None,
        stream_outcomes: list[list[str | Exception] | ProviderError] | None = None,
        on_call: Callable[[], None] | None = None,
    ) -> None:
        self.name = name
        self._chat_outcomes = list(chat_outcomes or [])
        self._stream_outcomes = list(stream_outcomes or [])
        self._on_call = on_call
        self.chat_calls = 0
        self.stream_calls = 0

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.chat_calls += 1
        if self._on_call is not None:
            self._on_call()
        outcome = (
            self._chat_outcomes.pop(0)
            if len(self._chat_outcomes) > 1
            else self._chat_outcomes[0]
        )
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        self.stream_calls += 1
        if self._on_call is not None:
            self._on_call()
        outcome = (
            self._stream_outcomes.pop(0)
            if len(self._stream_outcomes) > 1
            else self._stream_outcomes[0]
        )
        if isinstance(outcome, Exception):
            raise outcome
        for item in outcome:
            if isinstance(item, Exception):
                raise item
            yield item


async def _post_chat(
    router: Router,
    *,
    stream: bool = False,
    headers: dict[str, str] | None = None,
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
                    "messages": [{"role": "user", "content": "Sensitive prompt text"}],
                    "stream": stream,
                },
            )
    finally:
        app.dependency_overrides.pop(get_router, None)


async def test_success_on_first_try_no_retry_no_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    gemini = _ScriptedProvider("gemini", [_ok_response("from gemini")])
    ollama = _ScriptedProvider("ollama", [_ok_response("from ollama")])
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    router = Router(
        providers={"gemini": gemini, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        sleep=fake_sleep,
    )

    with caplog.at_level(logging.INFO, logger="llm_gateway"):
        response = await _post_chat(router)

    assert response.status_code == 200
    assert response.headers["x-gateway-provider-used"] == "gemini"
    assert response.headers["x-gateway-fallback"] == "false"
    assert gemini.chat_calls == 1
    assert ollama.chat_calls == 0
    assert sleep_delays == []
    assert "provider=gemini attempt=1 error_type=none backoff_ms=0.00" in caplog.text
    assert "provider_used=gemini fallback=false attempts=1" in caplog.text
    assert "Sensitive prompt text" not in caplog.text


async def test_retryable_failure_then_success_increasing_backoff() -> None:
    err_502 = ProviderError(502, "Upstream error", "api_error", retryable=True)
    gemini = _ScriptedProvider(
        "gemini", [err_502, err_502, _ok_response("recovered")]
    )
    ollama = _ScriptedProvider("ollama", [_ok_response("from ollama")])
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    router = Router(
        providers={"gemini": gemini, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        max_retries=2,
        backoff_base_seconds=0.5,
        backoff_max_seconds=4.0,
        sleep=fake_sleep,
    )

    response = await _post_chat(router)

    assert response.status_code == 200
    assert response.headers["x-gateway-provider-used"] == "gemini"
    assert response.headers["x-gateway-fallback"] == "false"
    assert gemini.chat_calls == 3
    assert ollama.chat_calls == 0
    assert len(sleep_delays) == 2
    assert sleep_delays[1] > sleep_delays[0]


async def test_429_respects_retry_after_capped_at_5s() -> None:
    err_429_cap = ProviderError(
        429, "Rate limit", "rate_limit_error", retryable=True, retry_after=12.0
    )
    err_429_small = ProviderError(
        429, "Rate limit", "rate_limit_error", retryable=True, retry_after=1.5
    )
    gemini = _ScriptedProvider(
        "gemini", [err_429_cap, err_429_small, _ok_response("ok")]
    )
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    router = Router(
        providers={"gemini": gemini},
        provider_order=["gemini"],
        max_retries=2,
        sleep=fake_sleep,
    )

    response = await _post_chat(router)

    assert response.status_code == 200
    assert sleep_delays == [5.0, 1.5]


async def test_gemini_5xx_falls_back_to_ollama() -> None:
    err_502 = ProviderError(502, "Upstream error", "api_error", retryable=True)
    gemini = _ScriptedProvider("gemini", [err_502])
    ollama = _ScriptedProvider("ollama", [_ok_response("from ollama")])
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    router = Router(
        providers={"gemini": gemini, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        max_retries=2,
        cb_failure_threshold=5,
        sleep=fake_sleep,
    )

    response = await _post_chat(router)

    assert response.status_code == 200
    assert response.headers["x-gateway-provider-used"] == "ollama"
    assert response.headers["x-gateway-fallback"] == "true"
    assert response.json()["choices"][0]["message"]["content"] == "from ollama"
    assert gemini.chat_calls == 3
    assert ollama.chat_calls == 1
    assert len(sleep_delays) == 2


@pytest.mark.parametrize(
    "error",
    [
        ProviderError(
            429,
            "Quota exceeded",
            "insufficient_quota",
            retryable=True,
            code="insufficient_quota",
        ),
        ProviderError(
            429,
            "Credit balance exhausted",
            "billing_error",
            retryable=True,
            code="credit_balance_exhausted",
        ),
        ProviderError(
            502,
            "Upstream authentication failed",
            "authentication_error",
            retryable=False,
            code="upstream_auth_failed",
        ),
        ProviderError(
            401,
            "Unauthorized",
            "authentication_error",
            retryable=True,
        ),
    ],
)
async def test_quota_and_auth_errors_never_retry_and_fallback_immediately(
    error: ProviderError,
) -> None:
    gemini = _ScriptedProvider("gemini", [error])
    ollama = _ScriptedProvider("ollama", [_ok_response("from ollama")])
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    router = Router(
        providers={"gemini": gemini, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        max_retries=2,
        sleep=fake_sleep,
    )

    response = await _post_chat(router)

    assert response.status_code == 200
    assert response.headers["x-gateway-provider-used"] == "ollama"
    assert response.headers["x-gateway-fallback"] == "true"
    assert gemini.chat_calls == 1
    assert ollama.chat_calls == 1
    assert sleep_delays == []


async def test_400_error_not_retried_and_not_counted_by_breaker() -> None:
    err_400 = ProviderError(
        400, "Bad request", "invalid_request_error", retryable=False
    )
    gemini = _ScriptedProvider("gemini", [err_400])
    ollama = _ScriptedProvider("ollama", [_ok_response("from ollama")])

    router = Router(
        providers={"gemini": gemini, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        max_retries=2,
        cb_failure_threshold=1,
    )

    response = await _post_chat(router)

    assert response.status_code == 200
    assert gemini.chat_calls == 1
    breaker = router.get_breaker("gemini")
    assert breaker is not None
    assert breaker.state == CircuitState.CLOSED
    assert breaker.failure_count == 0


async def test_circuit_opens_after_threshold_and_skips_provider(
    caplog: pytest.LogCaptureFixture,
) -> None:
    err_502 = ProviderError(502, "Down", "api_error", retryable=True)
    gemini = _ScriptedProvider("gemini", [err_502])
    ollama = _ScriptedProvider("ollama", [_ok_response("from ollama")])

    async def fake_sleep(delay: float) -> None:
        return None

    router = Router(
        providers={"gemini": gemini, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        max_retries=2,
        cb_failure_threshold=3,
        sleep=fake_sleep,
    )

    with caplog.at_level(logging.WARNING, logger="llm_gateway"):
        resp1 = await _post_chat(router)
        resp2 = await _post_chat(router)

    assert resp1.status_code == 200
    assert resp2.status_code == 200
    assert gemini.chat_calls == 3  # 1st request tried 3 times -> tripped breaker
    assert ollama.chat_calls == 2  # 2nd request skipped Gemini completely
    assert "provider=gemini circuit=CLOSED->OPEN" in caplog.text


def test_circuit_breaker_half_open_probe_lifecycle(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = _FakeClock(start=1000.0)
    breaker = CircuitBreaker(
        name="gemini",
        failure_threshold=2,
        cooldown_seconds=30.0,
        clock=clock,
    )

    with caplog.at_level(logging.WARNING, logger="llm_gateway"):
        assert breaker.allow_request() is True
        breaker.record_failure(retryable=False)  # 400 does not count
        assert breaker.state == CircuitState.CLOSED

        breaker.record_failure(retryable=True)
        breaker.record_failure(retryable=True)
        assert breaker.state == CircuitState.OPEN
        assert breaker.allow_request() is False

        # Before cooldown expires, stay OPEN
        clock.advance(29.0)
        assert breaker.allow_request() is False

        # After cooldown, transition to HALF_OPEN and allow ONLY one probe
        clock.advance(1.0)
        assert breaker.allow_request() is True
        assert breaker.state == CircuitState.HALF_OPEN
        assert breaker.allow_request() is False

        # Probe fails -> back to OPEN
        breaker.record_failure(retryable=True)
        assert breaker.state == CircuitState.OPEN
        assert breaker.allow_request() is False

        # Wait another cooldown, probe succeeds -> CLOSED
        clock.advance(30.0)
        assert breaker.allow_request() is True
        assert breaker.state == CircuitState.HALF_OPEN
        breaker.record_success()
        assert breaker.state == CircuitState.CLOSED
        assert breaker.failure_count == 0

    assert "provider=gemini circuit=CLOSED->OPEN" in caplog.text
    assert "provider=gemini circuit=OPEN->HALF_OPEN" in caplog.text
    assert "provider=gemini circuit=HALF_OPEN->OPEN" in caplog.text
    assert "provider=gemini circuit=HALF_OPEN->CLOSED" in caplog.text


async def test_all_providers_fail_returns_503_without_upstream_details() -> None:
    gemini = _ScriptedProvider(
        "gemini",
        [ProviderError(502, "secret gemini internal trace", "api_error", retryable=True)],
    )
    ollama = _ScriptedProvider(
        "ollama",
        [ProviderError(504, "http://localhost:11434 timed out", "timeout_error", retryable=True)],
    )

    async def fake_sleep(delay: float) -> None:
        return None

    router = Router(
        providers={"gemini": gemini, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        max_retries=1,
        sleep=fake_sleep,
    )

    response = await _post_chat(router)

    assert response.status_code == 503
    assert response.json() == {
        "error": {
            "message": "All providers unavailable",
            "type": "api_error",
            "code": "all_providers_unavailable",
        }
    }
    assert "secret gemini" not in response.text
    assert "localhost:11434" not in response.text


async def test_streaming_prestream_failure_falls_back_to_ollama() -> None:
    gemini = _ScriptedProvider(
        "gemini",
        stream_outcomes=[
            ProviderError(502, "Gemini down", "api_error", retryable=True)
        ],
    )
    ollama = _ScriptedProvider(
        "ollama",
        stream_outcomes=[
            [
                'data: {"choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n',
                "data: [DONE]\n\n",
            ]
        ],
    )

    async def fake_sleep(delay: float) -> None:
        return None

    router = Router(
        providers={"gemini": gemini, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        max_retries=1,
        sleep=fake_sleep,
    )

    response = await _post_chat(router, stream=True)

    assert response.status_code == 200
    assert response.headers["x-gateway-provider-used"] == "ollama"
    assert response.headers["x-gateway-fallback"] == "true"
    assert gemini.stream_calls == 2
    assert ollama.stream_calls == 1
    assert 'delta":{"content":"Hi"}' in response.text
    assert "data: [DONE]" in response.text


async def test_streaming_midstream_failure_emits_error_and_done_without_switching() -> None:
    gemini = _ScriptedProvider(
        "gemini",
        stream_outcomes=[
            [
                'data: {"choices":[{"index":0,"delta":{"content":"Part 1"}}]}\n\n',
                httpx.ReadError("mid-stream socket drop"),
            ]
        ],
    )
    ollama = _ScriptedProvider(
        "ollama",
        stream_outcomes=[['data: {"choices":[{"index":0,"delta":{"content":"Fallback"}}]}\n\n', "data: [DONE]\n\n"]],
    )

    router = Router(
        providers={"gemini": gemini, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        max_retries=2,
    )

    response = await _post_chat(router, stream=True)

    assert response.status_code == 200
    assert response.headers["x-gateway-provider-used"] == "gemini"
    assert response.headers["x-gateway-fallback"] == "false"
    assert ollama.stream_calls == 0

    data_lines = [
        line for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert data_lines == [
        'data: {"choices":[{"index":0,"delta":{"content":"Part 1"}}]}',
        'data: {"error": {"message": "stream interrupted", "type": "upstream_error", "code": "stream_interrupted"}}',
        "data: [DONE]",
    ]


async def test_pinned_provider_retries_and_uses_breaker_without_fallback() -> None:
    err_502 = ProviderError(502, "Blip", "api_error", retryable=True)
    gemini = _ScriptedProvider("gemini", [err_502, _ok_response("ok after retry")])
    ollama = _ScriptedProvider("ollama", [_ok_response("from ollama")])

    async def fake_sleep(delay: float) -> None:
        return None

    router = Router(
        providers={"gemini": gemini, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        max_retries=2,
        sleep=fake_sleep,
    )

    # 1. Retry succeeds on pinned provider
    resp_ok = await _post_chat(router, headers={"X-Gateway-Provider": "gemini"})
    assert resp_ok.status_code == 200
    assert resp_ok.headers["x-gateway-provider-used"] == "gemini"
    assert resp_ok.headers["x-gateway-fallback"] == "false"
    assert ollama.chat_calls == 0

    # 2. Pinned provider fails completely -> does NOT fall back to ollama
    gemini_broken = _ScriptedProvider("gemini", [err_502])
    router_broken = Router(
        providers={"gemini": gemini_broken, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        max_retries=1,
        cb_failure_threshold=2,
        sleep=fake_sleep,
    )
    resp_fail = await _post_chat(
        router_broken, headers={"X-Gateway-Provider": "gemini"}
    )
    assert resp_fail.status_code == 503
    assert ollama.chat_calls == 0
    assert gemini_broken.chat_calls == 2

    # Circuit is now OPEN -> pinned request skips Gemini immediately
    resp_open = await _post_chat(
        router_broken, headers={"X-Gateway-Provider": "gemini"}
    )
    assert resp_open.status_code == 503
    assert gemini_broken.chat_calls == 2


async def test_total_timeout_budget_enforced_with_fake_clock() -> None:
    clock = _FakeClock(start=0.0)
    err_502 = ProviderError(502, "Slow fail", "api_error", retryable=True)
    gemini = _ScriptedProvider(
        "gemini", [err_502], on_call=lambda: clock.advance(6.0)
    )
    ollama = _ScriptedProvider("ollama", [_ok_response("should not reach")])
    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)
        clock.advance(delay)

    router = Router(
        providers={"gemini": gemini, "ollama": ollama},
        provider_order=["gemini", "ollama"],
        max_retries=5,
        backoff_base_seconds=1.0,
        total_timeout_seconds=10.0,
        clock=clock,
        sleep=fake_sleep,
    )

    response = await _post_chat(router)

    assert response.status_code == 504
    assert response.json()["error"]["type"] == "timeout_error"
    assert ollama.chat_calls == 0
    assert gemini.chat_calls == 2  # 6s + 1s sleep + 6s = 13s > 10s budget -> stops!
