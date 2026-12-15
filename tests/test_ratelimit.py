import asyncio
from collections.abc import AsyncIterator
import io
import json
import logging
import time
import uuid

import anyio
import httpx
from pydantic import SecretStr
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth import generate_api_key
from app.config import settings
from app.logging_config import JsonFormatter, RequestIdFilter
from app.main import app, get_router
from app.models import ApiKey, Tenant, UsageLog
from app.providers.base import Provider, ProviderError
from app.ratelimit import TOKEN_BUCKET_LUA, get_redis_client
from app.router import Router
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChatUsage,
)
from app.usage import flush_background_tasks
from tests.fake_redis import FakeRedis


def _ok_response() -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-rl-test",
        object="chat.completion",
        created=int(time.time()),
        model="gemini-3.5-flash-lite",
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content="Allowed"),
                finish_reason="stop",
            )
        ],
        usage=ChatUsage(prompt_tokens=3, completion_tokens=1, total_tokens=4),
    )


class _ControlledProvider(Provider):
    """Test provider supporting gated concurrency, errors, and slow streams."""

    name = "gemini"

    def __init__(
        self,
        *,
        entered: anyio.Event | None = None,
        release: anyio.Event | None = None,
        error: ProviderError | None = None,
    ) -> None:
        self._entered = entered
        self._release = release
        self._error = error
        self.calls = 0

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.calls += 1
        if self._entered is not None:
            self._entered.set()
        if self._release is not None:
            await self._release.wait()
        if self._error is not None:
            raise self._error
        return _ok_response()

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        self.calls += 1
        if self._error is not None:
            raise self._error
        yield 'data: {"choices":[{"index":0,"delta":{"content":"chunk1"}}]}\n\n'
        if self._entered is not None:
            self._entered.set()
        if self._release is not None:
            await self._release.wait()
        yield "data: [DONE]\n\n"


async def _create_tenant_and_key(
    session_factory: async_sessionmaker[AsyncSession],
    name: str,
    *,
    rpm_limit: int | None = None,
    daily_request_quota: int | None = None,
    max_concurrent: int | None = None,
) -> tuple[uuid.UUID, str]:
    raw_key, prefix, key_hash = generate_api_key()
    async with session_factory() as session:
        tenant = Tenant(
            name=name,
            rpm_limit=rpm_limit,
            daily_request_quota=daily_request_quota,
            max_concurrent=max_concurrent,
        )
        session.add(tenant)
        await session.flush()
        session.add(
            ApiKey(
                tenant_id=tenant.id,
                key_prefix=prefix,
                key_hash=key_hash,
                label="test",
            )
        )
        await session.commit()
        return tenant.id, raw_key


async def _post_chat(
    api_key: str,
    *,
    stream: bool = False,
    request_id: str | None = None,
) -> httpx.Response:
    headers = {"Authorization": f"Bearer {api_key}"}
    if request_id is not None:
        headers["X-Request-ID"] = request_id
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        return await client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"messages": [{"role": "user", "content": "Hi"}], "stream": stream},
        )


async def test_under_limit_all_pass_and_headers_decrease(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, key = await _create_tenant_and_key(
        db_session_factory,
        "steady-tenant",
        rpm_limit=5,
        daily_request_quota=10,
        max_concurrent=2,
    )
    app.dependency_overrides[get_router] = lambda: Router(
        providers={"gemini": _ControlledProvider()}, max_retries=0
    )
    try:
        r1 = await _post_chat(key)
        r2 = await _post_chat(key)
        r3 = await _post_chat(key)
    finally:
        app.dependency_overrides.pop(get_router, None)

    for resp in (r1, r2, r3):
        assert resp.status_code == 200
        assert resp.headers["x-ratelimit-limit"] == "5"

    assert int(r1.headers["x-ratelimit-remaining"]) == 4
    assert int(r2.headers["x-ratelimit-remaining"]) == 3
    assert int(r3.headers["x-ratelimit-remaining"]) == 2
    assert r1.headers["x-quota-remaining-day"] == "9"
    assert r2.headers["x-quota-remaining-day"] == "8"
    assert r3.headers["x-quota-remaining-day"] == "7"
    assert int(r3.headers["x-ratelimit-reset"]) >= 1


async def test_burst_above_rpm_429_then_recovers_after_refill_and_logs(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    now = 1_700_000_000.0
    fake_redis = FakeRedis(clock=lambda: now)
    app.dependency_overrides[get_redis_client] = lambda: fake_redis

    log_stream = io.StringIO()
    handler = logging.StreamHandler(log_stream)
    handler.setLevel(logging.INFO)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RequestIdFilter())
    gw_logger = logging.getLogger("llm_gateway")
    gw_logger.addHandler(handler)

    provider = _ControlledProvider()
    router = Router(providers={"gemini": provider}, max_retries=0)
    app.dependency_overrides[get_router] = lambda: router

    try:
        tenant_id, key = await _create_tenant_and_key(
            db_session_factory,
            "burst-tenant",
            rpm_limit=2,
            daily_request_quota=5,
            max_concurrent=2,
        )

        assert (await _post_chat(key)).status_code == 200
        assert (await _post_chat(key)).status_code == 200

        rejected = await _post_chat(key, request_id="req-rl-429")
        assert rejected.status_code == 429
        assert int(rejected.headers["retry-after"]) >= 1
        assert rejected.headers["x-ratelimit-limit"] == "2"
        assert rejected.headers["x-ratelimit-remaining"] == "0"
        assert rejected.headers["x-quota-remaining-day"] == "3"
        assert rejected.json() == {
            "error": {
                "message": "Rate limit exceeded. Please retry later.",
                "type": "rate_limit_error",
                "code": "rate_limit_exceeded",
            }
        }
        # Rejected request must not touch router/breaker or consume daily quota.
        assert provider.calls == 2

        # Refill rate = 2 / 60 per second -> advancing 30s refills 1 full token.
        now += 30.0
        recovered = await _post_chat(key)
        assert recovered.status_code == 200
        assert recovered.headers["x-quota-remaining-day"] == "2"

        await flush_background_tasks(app)
        async with db_session_factory() as session:
            rows = (
                await session.execute(
                    select(UsageLog).where(UsageLog.tenant_id == tenant_id)
                )
            ).scalars().all()
        rejected_rows = [r for r in rows if r.status == 429]
        assert len(rejected_rows) == 1
        assert rejected_rows[0].provider is None
        assert rejected_rows[0].request_id == "req-rl-429"

        log_records = [
            json.loads(line)
            for line in log_stream.getvalue().splitlines()
            if line.strip()
        ]
        rl_events = [r for r in log_records if r.get("event") == "rate_limited"]
        assert len(rl_events) == 1
        assert rl_events[0]["request_id"] == "req-rl-429"
        assert rl_events[0]["tenant_id"] == str(tenant_id)
        assert rl_events[0]["limit"] == "rate"
        assert rl_events[0]["retry_after"] >= 1
    finally:
        gw_logger.removeHandler(handler)
        app.dependency_overrides.pop(get_router, None)
        app.dependency_overrides.pop(get_redis_client, None)


async def test_two_tenants_are_isolated(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, key_a = await _create_tenant_and_key(
        db_session_factory, "tenant-a", rpm_limit=1, daily_request_quota=10
    )
    _, key_b = await _create_tenant_and_key(
        db_session_factory, "tenant-b", rpm_limit=1, daily_request_quota=10
    )
    app.dependency_overrides[get_router] = lambda: Router(
        providers={"gemini": _ControlledProvider()}, max_retries=0
    )
    try:
        assert (await _post_chat(key_a)).status_code == 200
        assert (await _post_chat(key_a)).status_code == 429
        # Tenant B is completely unaffected by Tenant A's burst.
        assert (await _post_chat(key_b)).status_code == 200
    finally:
        app.dependency_overrides.pop(get_router, None)


async def test_concurrency_cap_releases_after_completion_error_and_stream_disconnect(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, key = await _create_tenant_and_key(
        db_session_factory,
        "conc-tenant",
        rpm_limit=60,
        daily_request_quota=100,
        max_concurrent=1,
    )

    # 1. Active request holds the single slot; second concurrent request gets 429.
    entered = anyio.Event()
    release = anyio.Event()
    gated_provider = _ControlledProvider(entered=entered, release=release)
    app.dependency_overrides[get_router] = lambda: Router(
        providers={"gemini": gated_provider}, max_retries=0
    )
    try:
        first_task = asyncio.create_task(_post_chat(key))
        await entered.wait()

        second_resp = await _post_chat(key)
        assert second_resp.status_code == 429
        assert second_resp.json()["error"]["code"] == "too_many_concurrent_requests"
        assert second_resp.headers["retry-after"] == "1"

        release.set()
        first_resp = await first_task
        assert first_resp.status_code == 200

        # Slot released after normal completion -> next request succeeds.
        assert (await _post_chat(key)).status_code == 200

        # 2. Upstream ProviderError still releases concurrency slot & keeps RL headers.
        failing_provider = _ControlledProvider(
            error=ProviderError(502, "boom", "api_error", retryable=False)
        )
        app.dependency_overrides[get_router] = lambda: Router(
            providers={"gemini": failing_provider}, max_retries=0
        )
        err_resp = await _post_chat(key)
        assert err_resp.status_code == 503
        assert "x-ratelimit-limit" in err_resp.headers

        app.dependency_overrides[get_router] = lambda: Router(
            providers={"gemini": _ControlledProvider()}, max_retries=0
        )
        assert (await _post_chat(key)).status_code == 200

        # 3. Streaming client disconnect releases concurrency slot in finally.
        stream_entered = anyio.Event()
        stream_release = anyio.Event()
        slow_stream_provider = _ControlledProvider(
            entered=stream_entered, release=stream_release
        )
        app.dependency_overrides[get_router] = lambda: Router(
            providers={"gemini": slow_stream_provider}, max_retries=0
        )

        body_bytes = json.dumps(
            {"messages": [{"role": "user", "content": "Hi"}], "stream": True}
        ).encode()
        sent_body = False
        first_chunk_sent = anyio.Event()

        async def receive() -> dict:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await first_chunk_sent.wait()
            stream_release.set()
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
                (b"authorization", f"Bearer {key}".encode()),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
            "state": {},
        }
        await asyncio.wait_for(app(scope, receive, send), timeout=2.0)

        app.dependency_overrides[get_router] = lambda: Router(
            providers={"gemini": _ControlledProvider()}, max_retries=0
        )
        assert (await _post_chat(key)).status_code == 200
    finally:
        app.dependency_overrides.pop(get_router, None)


async def test_daily_quota_exhaustion_and_rejected_requests_do_not_consume_quota(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, key = await _create_tenant_and_key(
        db_session_factory,
        "quota-tenant",
        rpm_limit=1,
        daily_request_quota=2,
        max_concurrent=2,
    )
    now = 1_700_000_000.0
    fake_redis = FakeRedis(clock=lambda: now)
    app.dependency_overrides[get_redis_client] = lambda: fake_redis
    app.dependency_overrides[get_router] = lambda: Router(
        providers={"gemini": _ControlledProvider()}, max_retries=0
    )
    try:
        r1 = await _post_chat(key)
        assert r1.status_code == 200
        assert r1.headers["x-quota-remaining-day"] == "1"

        # Rejected by RPM -> must NOT consume the remaining daily quota slot.
        r_rpm = await _post_chat(key)
        assert r_rpm.status_code == 429
        assert r_rpm.json()["error"]["code"] == "rate_limit_exceeded"
        assert r_rpm.headers["x-quota-remaining-day"] == "1"

        # Advance 60s so RPM refills; second allowed request uses the last daily quota.
        now += 60.0
        r2 = await _post_chat(key)
        assert r2.status_code == 200
        assert r2.headers["x-quota-remaining-day"] == "0"

        # Advance 60s so RPM is full; daily quota is now 0 -> quota_exceeded.
        now += 60.0
        r3 = await _post_chat(key)
        assert r3.status_code == 429
        assert r3.json()["error"]["code"] == "quota_exceeded"
        assert int(r3.headers["retry-after"]) >= 1
        assert r3.headers["x-quota-remaining-day"] == "0"
    finally:
        app.dependency_overrides.pop(get_router, None)
        app.dependency_overrides.pop(get_redis_client, None)


async def test_admin_limits_override_reset_and_usage_rate_limited_count(
    db_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "admin_api_key", SecretStr("admin-secret"))
    admin_headers = {"Authorization": "Bearer admin-secret"}
    app.dependency_overrides[get_router] = lambda: Router(
        providers={"gemini": _ControlledProvider()}, max_retries=0
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            t_resp = await client.post(
                "/admin/tenants", headers=admin_headers, json={"name": "custom-limits"}
            )
            tenant_id = t_resp.json()["id"]

            # GET /admin/tenants/{id} shows defaults initially
            detail = (
                await client.get(f"/admin/tenants/{tenant_id}", headers=admin_headers)
            ).json()
            assert detail["rpm_limit"] == settings.default_rpm_limit
            assert detail["daily_request_quota"] == settings.default_daily_request_quota
            assert detail["max_concurrent"] == settings.default_max_concurrent
            assert detail["overrides"] == {
                "rpm_limit": None,
                "daily_request_quota": None,
                "max_concurrent": None,
                "monthly_budget_usd": None,
            }

            # Override RPM to 1 via PATCH -> takes effect immediately
            patched = (
                await client.patch(
                    f"/admin/tenants/{tenant_id}/limits",
                    headers=admin_headers,
                    json={"rpm_limit": 1, "daily_request_quota": 5},
                )
            ).json()
            assert patched["rpm_limit"] == 1
            assert patched["daily_request_quota"] == 5
            assert patched["overrides"]["rpm_limit"] == 1

            key = (
                await client.post(
                    f"/admin/tenants/{tenant_id}/keys",
                    headers=admin_headers,
                    json={"label": "main"},
                )
            ).json()["key"]

            ok_resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"messages": [{"role": "user", "content": "Hi"}]},
            )
            assert ok_resp.status_code == 200
            assert ok_resp.headers["x-ratelimit-limit"] == "1"

            rl_resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={"messages": [{"role": "user", "content": "Hi"}]},
            )
            assert rl_resp.status_code == 429

            await flush_background_tasks(app)

            # Usage endpoint includes rate_limited_count separately
            usage = (
                await client.get(
                    f"/admin/tenants/{tenant_id}/usage?days=7", headers=admin_headers
                )
            ).json()
            assert len(usage["daily"]) == 1
            assert usage["daily"][0]["request_count"] == 2
            assert usage["daily"][0]["error_count"] == 1
            assert usage["daily"][0]["rate_limited_count"] == 1

            # Null resets limits back to defaults
            reset = (
                await client.patch(
                    f"/admin/tenants/{tenant_id}/limits",
                    headers=admin_headers,
                    json={"rpm_limit": None, "daily_request_quota": None},
                )
            ).json()
            assert reset["rpm_limit"] == settings.default_rpm_limit
            assert reset["daily_request_quota"] == settings.default_daily_request_quota
            assert reset["overrides"]["rpm_limit"] is None
    finally:
        app.dependency_overrides.pop(get_router, None)


async def test_redis_down_fail_open_warns_and_fail_closed_returns_503(
    db_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _BrokenRedis:
        async def incr(self, _key: str) -> int:
            raise RedisConnectionError("connection refused")

    _, key = await _create_tenant_and_key(db_session_factory, "redis-down-tenant")
    app.dependency_overrides[get_redis_client] = lambda: _BrokenRedis()
    app.dependency_overrides[get_router] = lambda: Router(
        providers={"gemini": _ControlledProvider()}, max_retries=0
    )
    try:
        # fail-open (default): succeeds + logs WARNING with error type
        monkeypatch.setattr(settings, "rate_limit_fail_mode", "open")
        with caplog.at_level(logging.WARNING, logger="llm_gateway"):
            open_resp = await _post_chat(key)
        assert open_resp.status_code == 200
        assert "ConnectionError" in caplog.text

        # fail-closed: returns 503
        monkeypatch.setattr(settings, "rate_limit_fail_mode", "closed")
        closed_resp = await _post_chat(key)
        assert closed_resp.status_code == 503
        assert closed_resp.json()["error"]["code"] == "rate_limiter_unavailable"
    finally:
        app.dependency_overrides.pop(get_router, None)
        app.dependency_overrides.pop(get_redis_client, None)


async def test_lua_script_atomicity_under_concurrent_gather(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    redis_client = app.state.redis_client
    key = f"rl:bucket:atomicity-{uuid.uuid4()}"
    capacity = 5
    refill_rate = capacity / 60.0

    results = await asyncio.gather(
        *[
            redis_client.eval(TOKEN_BUCKET_LUA, 1, key, str(capacity))
            for _ in range(15)
        ]
    )
    allowed_count = sum(1 for res in results if int(res[0]) == 1)
    assert allowed_count == capacity
