from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
import io
import json
import logging
import time
import uuid

import httpx
from pydantic import SecretStr
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth import hash_api_key
from app.config import settings
from app.logging_config import JsonFormatter, RequestIdFilter
from app.main import app, get_router
from app.models import ApiKey, Tenant, UsageLog
from app.providers.base import Provider, ProviderError
from app.router import Router
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChatUsage,
)
from app.usage import flush_background_tasks


def _ok_response(model: str = "gemini-3.5-flash-lite") -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-admin-test",
        object="chat.completion",
        created=int(time.time()),
        model=model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content="Hello!"),
                finish_reason="stop",
            )
        ],
        usage=ChatUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


class _FakeProvider(Provider):
    name = "gemini"

    def __init__(self, fail: bool = False) -> None:
        self._fail = fail

    async def chat(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        if self._fail:
            raise ProviderError(502, "Upstream down", "api_error", retryable=False)
        return _ok_response()

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        if self._fail:
            raise ProviderError(502, "Upstream down", "api_error", retryable=False)
        yield 'data: {"choices":[{"index":0,"delta":{"content":"hi"}}]}\n\n'
        yield "data: [DONE]\n\n"


async def test_admin_endpoints_return_404_when_admin_key_unset(
    db_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "admin_api_key", None)
    fake_id = uuid.uuid4()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        assert (
            await client.post(
                "/admin/tenants",
                headers={"Authorization": "Bearer anything"},
                json={"name": "acme"},
            )
        ).status_code == 404
        assert (await client.get("/admin/tenants")).status_code == 404
        assert (
            await client.post(
                f"/admin/tenants/{fake_id}/keys", json={"label": "default"}
            )
        ).status_code == 404
        assert (await client.delete(f"/admin/keys/{fake_id}")).status_code == 404
        assert (
            await client.post(f"/admin/tenants/{fake_id}/disable")
        ).status_code == 404
        assert (await client.get(f"/admin/tenants/{fake_id}/usage")).status_code == 404


async def test_admin_endpoints_reject_missing_or_wrong_admin_key(
    db_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "admin_api_key", SecretStr("super-admin-secret"))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        missing = await client.get("/admin/tenants")
        wrong = await client.post(
            "/admin/tenants",
            headers={"Authorization": "Bearer wrong-admin-key"},
            json={"name": "acme"},
        )

    assert missing.status_code == 401
    assert wrong.status_code == 401


async def test_full_key_lifecycle_usage_logging_and_no_plaintext_in_db(
    db_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "admin_api_key", SecretStr("admin-secret"))
    admin_headers = {"Authorization": "Bearer admin-secret"}

    log_stream = io.StringIO()
    handler = logging.StreamHandler(log_stream)
    handler.setLevel(logging.INFO)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RequestIdFilter())
    gw_logger = logging.getLogger("llm_gateway")
    gw_logger.addHandler(handler)

    router = Router(providers={"gemini": _FakeProvider()}, max_retries=0)
    app.dependency_overrides[get_router] = lambda: router

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            # 1. Create tenant
            tenant_resp = await client.post(
                "/admin/tenants", headers=admin_headers, json={"name": "acme"}
            )
            assert tenant_resp.status_code == 201
            tenant_id = tenant_resp.json()["id"]

            # 2. Issue key -> full key returned ONCE
            key_resp = await client.post(
                f"/admin/tenants/{tenant_id}/keys",
                headers=admin_headers,
                json={"label": "cli"},
            )
            assert key_resp.status_code == 201
            key_data = key_resp.json()
            full_key = key_data["key"]
            key_id = key_data["id"]
            assert full_key.startswith("gw_")
            assert key_data["key_prefix"] == full_key[:8]

            # DB must not contain plaintext key
            async with db_session_factory() as session:
                db_key = (
                    await session.execute(select(ApiKey).where(ApiKey.id == uuid.UUID(key_id)))
                ).scalar_one()
                assert db_key.key_hash == hash_api_key(full_key)
                assert db_key.key_hash != full_key
                assert full_key not in db_key.key_prefix

            # List tenants returns active_key_count=1 and never returns plaintext key or hash
            list_resp = await client.get("/admin/tenants", headers=admin_headers)
            assert list_resp.status_code == 200
            assert list_resp.json()[0]["active_key_count"] == 1
            assert full_key not in list_resp.text
            assert db_key.key_hash not in list_resp.text

            # 3. Use key on /v1/chat/completions (non-streaming and streaming)
            chat_resp = await client.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {full_key}",
                    "X-Request-ID": "req-tenant-sync",
                },
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert chat_resp.status_code == 200

            stream_resp = await client.post(
                "/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {full_key}",
                    "X-Request-ID": "req-tenant-stream",
                },
                json={
                    "model": "gemini-3.5-flash-lite",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            assert stream_resp.status_code == 200

            await flush_background_tasks(app)

            # Verify usage_logs rows (background tasks may commit in either order)
            async with db_session_factory() as session:
                usage_rows = (await session.execute(select(UsageLog))).scalars().all()
            assert len(usage_rows) == 2
            by_req = {row.request_id: row for row in usage_rows}
            sync_row = by_req["req-tenant-sync"]
            stream_row = by_req["req-tenant-stream"]
            assert sync_row.request_id == "req-tenant-sync"
            assert str(sync_row.tenant_id) == tenant_id
            assert str(sync_row.api_key_id) == key_id
            assert sync_row.provider == "gemini"
            assert sync_row.model == "gemini-3.5-flash-lite"
            assert sync_row.status == 200
            assert sync_row.prompt_tokens == 10
            assert sync_row.completion_tokens == 5
            assert sync_row.total_tokens == 15
            assert sync_row.stream is False
            assert sync_row.fallback_used is False

            assert stream_row.request_id == "req-tenant-stream"
            assert stream_row.stream is True
            assert stream_row.time_to_first_chunk_ms is not None

            # 4. Revoke key (idempotent) -> immediately 401 and active_key_count=0
            rev1 = await client.delete(f"/admin/keys/{key_id}", headers=admin_headers)
            rev2 = await client.delete(f"/admin/keys/{key_id}", headers=admin_headers)
            assert rev1.status_code == 200
            assert rev2.status_code == 200
            assert rev1.json()["revoked_at"] == rev2.json()["revoked_at"]

            list_after_revoke = await client.get("/admin/tenants", headers=admin_headers)
            assert list_after_revoke.json()[0]["active_key_count"] == 0

            denied_after_revoke = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {full_key}"},
                json={"messages": [{"role": "user", "content": "Hi"}]},
            )
            assert denied_after_revoke.status_code == 401

            # 5. Issue second key, then disable tenant -> immediately 401
            key2_resp = await client.post(
                f"/admin/tenants/{tenant_id}/keys",
                headers=admin_headers,
                json={"label": "backup"},
            )
            key2 = key2_resp.json()["key"]

            dis_resp = await client.post(
                f"/admin/tenants/{tenant_id}/disable", headers=admin_headers
            )
            assert dis_resp.status_code == 200
            assert dis_resp.json()["disabled_at"] is not None

            denied_after_disable = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key2}"},
                json={"messages": [{"role": "user", "content": "Hi"}]},
            )
            assert denied_after_disable.status_code == 401

        # Verify logs include tenant_id & api_key_id and never contain plaintext keys/hashes
        raw_logs = log_stream.getvalue()
        assert full_key not in raw_logs
        assert key2 not in raw_logs
        assert db_key.key_hash not in raw_logs
        assert "Bearer " not in raw_logs

        log_records = [json.loads(line) for line in raw_logs.splitlines() if line.strip()]
        completed = [r for r in log_records if r.get("event") == "request_completed"]
        assert len(completed) == 2
        assert all(r["tenant_id"] == tenant_id for r in completed)
        assert all(r["api_key_id"] == key_id for r in completed)
    finally:
        gw_logger.removeHandler(handler)
        app.dependency_overrides.pop(get_router, None)


async def test_usage_endpoint_aggregates_by_day_and_handles_null_tokens(
    db_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "admin_api_key", SecretStr("admin-secret"))
    admin_headers = {"Authorization": "Bearer admin-secret"}

    now = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)
    day_today = now
    day_yesterday = now - timedelta(days=1)
    day_old = now - timedelta(days=10)

    async with db_session_factory() as session:
        tenant = Tenant(name="agg-tenant")
        other = Tenant(name="other-tenant")
        session.add_all([tenant, other])
        await session.flush()

        session.add_all(
            [
                # Yesterday: 2 requests (1 success, 1 error with null tokens)
                UsageLog(
                    created_at=day_yesterday,
                    request_id="r1",
                    tenant_id=tenant.id,
                    provider="gemini",
                    model="m1",
                    status=200,
                    latency_ms=100.0,
                    prompt_tokens=10,
                    completion_tokens=20,
                    total_tokens=30,
                    stream=False,
                    fallback_used=False,
                ),
                UsageLog(
                    created_at=day_yesterday,
                    request_id="r2",
                    tenant_id=tenant.id,
                    provider=None,
                    model="m1",
                    status=503,
                    latency_ms=300.0,
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    stream=False,
                    fallback_used=False,
                ),
                # Today: 1 request
                UsageLog(
                    created_at=day_today,
                    request_id="r3",
                    tenant_id=tenant.id,
                    provider="gemini",
                    model="m1",
                    status=200,
                    latency_ms=50.0,
                    prompt_tokens=5,
                    completion_tokens=5,
                    total_tokens=10,
                    stream=True,
                    fallback_used=False,
                ),
                # Outside 7-day window -> excluded
                UsageLog(
                    created_at=day_old,
                    request_id="r-old",
                    tenant_id=tenant.id,
                    provider="gemini",
                    model="m1",
                    status=200,
                    latency_ms=999.0,
                    prompt_tokens=100,
                    completion_tokens=100,
                    total_tokens=200,
                    stream=False,
                    fallback_used=False,
                ),
                # Other tenant -> excluded
                UsageLog(
                    created_at=day_today,
                    request_id="r-other",
                    tenant_id=other.id,
                    provider="gemini",
                    model="m1",
                    status=200,
                    latency_ms=10.0,
                    prompt_tokens=99,
                    completion_tokens=99,
                    total_tokens=198,
                    stream=False,
                    fallback_used=False,
                ),
            ]
        )
        await session.commit()
        tenant_id = tenant.id

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        resp = await client.get(
            f"/admin/tenants/{tenant_id}/usage?days=7", headers=admin_headers
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["tenant_id"] == str(tenant_id)
    assert body["days"] == 7
    assert len(body["daily"]) == 2

    y_bucket, t_bucket = body["daily"]
    assert y_bucket["date"] == day_yesterday.date().isoformat()
    assert y_bucket["request_count"] == 2
    assert y_bucket["error_count"] == 1
    assert y_bucket["avg_latency_ms"] == 200.0
    assert y_bucket["p95_latency_ms"] == 290.0
    assert y_bucket["prompt_tokens"] == 10
    assert y_bucket["completion_tokens"] == 20
    assert y_bucket["total_tokens"] == 30

    assert t_bucket["date"] == day_today.date().isoformat()
    assert t_bucket["request_count"] == 1
    assert t_bucket["error_count"] == 0
    assert t_bucket["avg_latency_ms"] == 50.0
    assert t_bucket["p95_latency_ms"] == 50.0
    assert t_bucket["total_tokens"] == 10


async def test_db_write_failure_during_usage_log_does_not_break_request(
    db_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(settings, "admin_api_key", SecretStr("admin-secret"))
    router = Router(providers={"gemini": _FakeProvider()}, max_retries=0)
    app.dependency_overrides[get_router] = lambda: router

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            t_resp = await client.post(
                "/admin/tenants",
                headers={"Authorization": "Bearer admin-secret"},
                json={"name": "resilient-tenant"},
            )
            t_id = t_resp.json()["id"]
            k_resp = await client.post(
                f"/admin/tenants/{t_id}/keys",
                headers={"Authorization": "Bearer admin-secret"},
                json={"label": "main"},
            )
            api_key = k_resp.json()["key"]

            # Auth succeeds via db_session_factory; simulate DB failure on background usage write
            def _broken_factory(_app):  # type: ignore[no-untyped-def]
                raise RuntimeError("simulated DB outage")

            monkeypatch.setattr("app.usage._get_or_init_session_factory", _broken_factory)

            with caplog.at_level(logging.WARNING, logger="llm_gateway"):
                chat_resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"messages": [{"role": "user", "content": "Hi"}]},
                )
                await flush_background_tasks(app)

        assert chat_resp.status_code == 200
        assert "Failed to write usage_logs row" in caplog.text
    finally:
        app.dependency_overrides.pop(get_router, None)


async def test_failed_v1_request_also_records_usage_row(
    db_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "admin_api_key", SecretStr("admin-secret"))
    router = Router(providers={"gemini": _FakeProvider(fail=True)}, max_retries=0)
    app.dependency_overrides[get_router] = lambda: router

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            t_resp = await client.post(
                "/admin/tenants",
                headers={"Authorization": "Bearer admin-secret"},
                json={"name": "err-tenant"},
            )
            t_id = t_resp.json()["id"]
            k_resp = await client.post(
                f"/admin/tenants/{t_id}/keys",
                headers={"Authorization": "Bearer admin-secret"},
                json={"label": "main"},
            )
            api_key = k_resp.json()["key"]

            err_resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "Hi"}]},
            )
            await flush_background_tasks(app)

        assert err_resp.status_code == 503
        async with db_session_factory() as session:
            row = (await session.execute(select(UsageLog))).scalar_one()
            assert row.status == 503
            assert row.provider is None
            assert row.prompt_tokens is None
            assert str(row.tenant_id) == t_id
    finally:
        app.dependency_overrides.pop(get_router, None)
