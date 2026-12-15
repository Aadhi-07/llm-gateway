from collections.abc import AsyncIterator
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
import logging
import math
import time
import uuid

import httpx
from pydantic import SecretStr
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth import generate_api_key
from app.config import settings
from app.main import app, get_router
from app.models import ApiKey, DailyUsage, Tenant, UsageLog
from app.pricing import _unpriced_warned, calculate_cost, upsert_model_price
from app.providers.base import Provider
from app.providers.gemini_provider import GeminiProvider
from app.providers.ollama import OllamaProvider
from app.rollup import rebuild_daily_usage, rollup_day
from app.router import Router
from app.schemas import ChatCompletionRequest
from app.usage import flush_background_tasks


class _MockByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


class _ScriptedStreamProvider(Provider):
    name = "gemini"

    def __init__(self, chunks: list[str]) -> None:
        self._chunks = chunks

    async def chat(self, request: ChatCompletionRequest):  # type: ignore[override]
        raise NotImplementedError

    async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
        for chunk in self._chunks:
            yield chunk


async def _create_tenant_and_key(
    session_factory: async_sessionmaker[AsyncSession],
    name: str,
    *,
    monthly_budget_usd: Decimal | None = None,
) -> tuple[uuid.UUID, str]:
    raw_key, prefix, key_hash = generate_api_key()
    async with session_factory() as session:
        tenant = Tenant(name=name, monthly_budget_usd=monthly_budget_usd)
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


async def test_streaming_with_usage_chunk_stores_provider_tokens_and_strips_unless_requested(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    tenant_id, key = await _create_tenant_and_key(db_session_factory, "stream-usage-co")
    captured_upstream_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_upstream_bodies.append(json.loads(request.content))
        events = [
            b'data: {"id":"c1","model":"gemini-3.5-flash-lite","choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n',
            b'data: {"id":"c1","model":"gemini-3.5-flash-lite","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
            b'data: {"id":"c1","model":"gemini-3.5-flash-lite","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":4,"total_tokens":16}}\n\n',
            b"data: [DONE]\n\n",
        ]
        return httpx.Response(200, stream=_MockByteStream(events))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as up_client:
        provider = GeminiProvider(client=up_client, api_key=SecretStr("test-key"))
        app.dependency_overrides[get_router] = lambda: Router(
            providers={"gemini": provider}, max_retries=0
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                # 1. Client did NOT request include_usage -> usage chunk stripped
                resp_no_usage = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": "gemini-3.5-flash-lite",
                        "stream": True,
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                )
                # 2. Client DID request include_usage -> usage chunk forwarded
                resp_with_usage = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": "gemini-3.5-flash-lite",
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                )
        finally:
            app.dependency_overrides.pop(get_router, None)

    await flush_background_tasks(app)

    # Upstream always receives stream_options={"include_usage": True}
    assert all(
        b.get("stream_options") == {"include_usage": True}
        for b in captured_upstream_bodies
    )

    assert "x-request-cost-usd" not in {
        k.lower() for k in resp_no_usage.headers.keys()
    }
    no_usage_lines = [
        line for line in resp_no_usage.text.splitlines() if line.startswith("data: ")
    ]
    assert len(no_usage_lines) == 3  # content + stop + [DONE]
    assert '"usage"' not in resp_no_usage.text

    with_usage_lines = [
        line for line in resp_with_usage.text.splitlines() if line.startswith("data: ")
    ]
    assert len(with_usage_lines) == 4  # content + stop + usage + [DONE]
    usage_event = json.loads(with_usage_lines[2][len("data: ") :])
    assert usage_event["usage"] == {
        "prompt_tokens": 12,
        "completion_tokens": 4,
        "total_tokens": 16,
    }

    async with db_session_factory() as session:
        rows = (
            await session.execute(
                select(UsageLog).where(UsageLog.tenant_id == tenant_id)
            )
        ).scalars().all()
    assert len(rows) == 2
    for row in rows:
        assert row.usage_source == "provider"
        assert row.prompt_tokens == 12
        assert row.completion_tokens == 4
        assert row.total_tokens == 16


async def test_streaming_without_usage_estimates_tokens_and_flags_estimated(
    db_session_factory: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
) -> None:
    tenant_id, key = await _create_tenant_and_key(db_session_factory, "estimate-co")
    # 9 chars completion -> ceil(9/4) = 3 completion tokens
    provider = _ScriptedStreamProvider(
        [
            'data: {"id":"c1","model":"gemini-3.5-flash-lite","choices":[{"index":0,"delta":{"content":"12345"}}]}\n\n',
            'data: {"id":"c1","model":"gemini-3.5-flash-lite","choices":[{"index":0,"delta":{"content":"6789"}}]}\n\n',
            'data: {"id":"c1","model":"gemini-3.5-flash-lite","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
            "data: [DONE]\n\n",
        ]
    )
    app.dependency_overrides[get_router] = lambda: Router(
        providers={"gemini": provider}, max_retries=0
    )
    # 13 chars prompt -> ceil(13/4) = 4 prompt tokens
    secret_prompt = "SecretPrompt!"
    try:
        with caplog.at_level(logging.INFO, logger="llm_gateway"):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": "gemini-3.5-flash-lite",
                        "stream": True,
                        "messages": [{"role": "user", "content": secret_prompt}],
                    },
                )
    finally:
        app.dependency_overrides.pop(get_router, None)

    assert resp.status_code == 200
    assert secret_prompt not in caplog.text
    assert "12345" not in caplog.text

    await flush_background_tasks(app)
    async with db_session_factory() as session:
        row = (
            await session.execute(
                select(UsageLog).where(UsageLog.tenant_id == tenant_id)
            )
        ).scalar_one()
    assert row.usage_source == "estimated"
    assert row.prompt_tokens == math.ceil(len(secret_prompt) / 4)
    assert row.completion_tokens == math.ceil(9 / 4)
    assert row.total_tokens == row.prompt_tokens + row.completion_tokens


async def test_ollama_final_object_counts_mapped_for_non_streaming_and_streaming(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    tenant_id, key = await _create_tenant_and_key(db_session_factory, "ollama-usage-co")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if not body.get("stream"):
            return httpx.Response(
                200,
                json={
                    "model": "llama3.2:1b",
                    "created_at": "2026-12-15T00:00:00Z",
                    "message": {"role": "assistant", "content": "Hi"},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 15,
                    "eval_count": 7,
                },
            )
        ndjson = [
            b'{"model":"llama3.2:1b","message":{"role":"assistant","content":"Hi"},"done":false}\n',
            b'{"model":"llama3.2:1b","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop","prompt_eval_count":21,"eval_count":9}\n',
        ]
        return httpx.Response(200, stream=_MockByteStream(ndjson))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as up_client:
        provider = OllamaProvider(client=up_client, model="llama3.2:1b")
        app.dependency_overrides[get_router] = lambda: Router(
            providers={"ollama": provider}, max_retries=0
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://test",
            ) as client:
                r_sync = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={"messages": [{"role": "user", "content": "Hi"}]},
                )
                r_stream = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "messages": [{"role": "user", "content": "Hi"}],
                    },
                )
        finally:
            app.dependency_overrides.pop(get_router, None)

    assert r_sync.status_code == 200
    assert r_sync.json()["usage"] == {
        "prompt_tokens": 15,
        "completion_tokens": 7,
        "total_tokens": 22,
    }
    assert r_stream.status_code == 200
    assert '"prompt_tokens": 21' in r_stream.text
    assert '"completion_tokens": 9' in r_stream.text

    await flush_background_tasks(app)
    async with db_session_factory() as session:
        rows = (
            await session.execute(
                select(UsageLog).where(UsageLog.tenant_id == tenant_id)
            )
        ).scalars().all()
    assert len(rows) == 2
    by_stream = {r.stream: r for r in rows}
    assert by_stream[False].usage_source == "provider"
    assert by_stream[False].total_tokens == 22
    assert by_stream[True].usage_source == "provider"
    assert by_stream[True].prompt_tokens == 21
    assert by_stream[True].completion_tokens == 9
    assert by_stream[True].total_tokens == 30


async def test_cost_uses_effective_price_when_changed_and_warns_once_for_unpriced(
    db_session_factory: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
) -> None:
    _unpriced_warned.clear()
    day_1 = date(2026, 12, 1)
    day_2 = date(2026, 12, 10)

    async with db_session_factory() as session:
        p1 = await upsert_model_price(
            session,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            input_per_million=Decimal("1.000000"),
            output_per_million=Decimal("2.000000"),
            effective_from=day_1,
        )
        p2 = await upsert_model_price(
            session,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            input_per_million=Decimal("4.000000"),
            output_per_million=Decimal("8.000000"),
            effective_from=day_2,
        )

        # Day 5 uses p1 ($1/M in, $2/M out)
        cost_before, ver_before = await calculate_cost(
            session,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            prompt_tokens=1_000_000,
            completion_tokens=500_000,
            on_date=date(2026, 12, 5),
        )
        assert cost_before == Decimal("2.000000")
        assert ver_before == str(p1.id)

        # Day 12 uses p2 ($4/M in, $8/M out)
        cost_after, ver_after = await calculate_cost(
            session,
            provider="gemini",
            model="gemini-3.5-flash-lite",
            prompt_tokens=1_000_000,
            completion_tokens=500_000,
            on_date=date(2026, 12, 12),
        )
        assert cost_after == Decimal("8.000000")
        assert ver_after == str(p2.id)

        # Unpriced model -> cost_usd None + single WARNING within the hour
        with caplog.at_level(logging.WARNING, logger="llm_gateway"):
            c_none_1, v_none_1 = await calculate_cost(
                session,
                provider="gemini",
                model="unpriced-model-x",
                prompt_tokens=100,
                completion_tokens=50,
                on_date=day_2,
            )
            c_none_2, v_none_2 = await calculate_cost(
                session,
                provider="gemini",
                model="unpriced-model-x",
                prompt_tokens=100,
                completion_tokens=50,
                on_date=day_2,
            )
        assert c_none_1 is None and v_none_1 is None
        assert c_none_2 is None and v_none_2 is None
        warnings = [
            rec for rec in caplog.records if "unpriced-model-x" in rec.getMessage()
        ]
        assert len(warnings) == 1


async def test_daily_rollup_is_idempotent_and_rebuild_reproduces(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    day = date(2026, 12, 14)
    ts = datetime(2026, 12, 14, 15, 0, 0, tzinfo=timezone.utc)

    async with db_session_factory() as session:
        t = Tenant(name="rollup-co")
        session.add(t)
        await session.flush()
        tenant_id = t.id
        session.add_all(
            [
                UsageLog(
                    created_at=ts,
                    request_id="r1",
                    tenant_id=tenant_id,
                    provider="gemini",
                    model="m1",
                    status=200,
                    latency_ms=50.0,
                    prompt_tokens=100,
                    completion_tokens=50,
                    total_tokens=150,
                    usage_source="provider",
                    cost_usd=Decimal("0.001500"),
                    stream=False,
                    fallback_used=False,
                ),
                UsageLog(
                    created_at=ts,
                    request_id="r2",
                    tenant_id=tenant_id,
                    provider=None,
                    model=None,
                    status=429,
                    latency_ms=1.0,
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    usage_source=None,
                    cost_usd=None,
                    stream=False,
                    fallback_used=False,
                ),
            ]
        )
        await session.commit()

        # Run rollup twice -> identical values
        await rollup_day(session, day)
        await rollup_day(session, day)
        du1 = await session.get(DailyUsage, (tenant_id, day))
        assert du1 is not None
        assert du1.requests == 2
        assert du1.errors == 1
        assert du1.rate_limited == 1
        assert du1.prompt_tokens == 100
        assert du1.completion_tokens == 50
        assert du1.cost_usd == Decimal("0.001500")

        # Mutate daily_usage, then rebuild from scratch -> exact values restored
        du1.requests = 999
        du1.cost_usd = Decimal("99.000000")
        await session.commit()

        await rebuild_daily_usage(session, [day])
        session.expire_all()
        du2 = await session.get(DailyUsage, (tenant_id, day))
        assert du2 is not None
        assert du2.requests == 2
        assert du2.cost_usd == Decimal("0.001500")


async def test_monthly_budget_guardrail_blocks_when_exceeded_and_allows_under(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    today = datetime.now(timezone.utc).date()
    yesterday = today - timedelta(days=1)

    t_under, key_under = await _create_tenant_and_key(
        db_session_factory, "under-budget", monthly_budget_usd=Decimal("10.000000")
    )
    t_over, key_over = await _create_tenant_and_key(
        db_session_factory, "over-budget", monthly_budget_usd=Decimal("5.000000")
    )

    async with db_session_factory() as session:
        # Seed past-day rollup if still in same month, plus today's usage_logs
        if yesterday.month == today.month:
            session.add(
                DailyUsage(
                    tenant_id=t_over,
                    day=yesterday,
                    requests=10,
                    errors=0,
                    rate_limited=0,
                    prompt_tokens=1000,
                    completion_tokens=1000,
                    cost_usd=Decimal("4.000000"),
                )
            )
            today_cost = Decimal("1.250000")
        else:
            today_cost = Decimal("5.250000")

        session.add(
            UsageLog(
                created_at=datetime.now(timezone.utc),
                request_id="seed-today-over",
                tenant_id=t_over,
                provider="gemini",
                model="m1",
                status=200,
                latency_ms=10.0,
                prompt_tokens=100,
                completion_tokens=100,
                total_tokens=200,
                usage_source="provider",
                cost_usd=today_cost,
                stream=False,
                fallback_used=False,
            )
        )
        session.add(
            UsageLog(
                created_at=datetime.now(timezone.utc),
                request_id="seed-today-under",
                tenant_id=t_under,
                provider="gemini",
                model="m1",
                status=200,
                latency_ms=10.0,
                prompt_tokens=100,
                completion_tokens=100,
                total_tokens=200,
                usage_source="provider",
                cost_usd=Decimal("1.000000"),
                stream=False,
                fallback_used=False,
            )
        )
        await session.commit()

    provider = _ScriptedStreamProvider([])

    class _OkChatProvider(Provider):
        name = "gemini"

        async def chat(self, request: ChatCompletionRequest):  # type: ignore[override]
            from app.schemas import (
                ChatCompletionChoice,
                ChatCompletionResponse,
                ChatMessage,
                ChatUsage,
            )

            return ChatCompletionResponse(
                id="chatcmpl-ok",
                created=int(time.time()),
                model="gemini-3.5-flash-lite",
                choices=[
                    ChatCompletionChoice(
                        message=ChatMessage(role="assistant", content="OK")
                    )
                ],
                usage=ChatUsage(
                    prompt_tokens=1, completion_tokens=1, total_tokens=2
                ),
            )

        async def stream_chat(self, request: ChatCompletionRequest) -> AsyncIterator[str]:
            yield "data: [DONE]\n\n"

    _ = provider
    app.dependency_overrides[get_router] = lambda: Router(
        providers={"gemini": _OkChatProvider()}, max_retries=0
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            ok_resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key_under}"},
                json={"messages": [{"role": "user", "content": "Hi"}]},
            )
            blocked_resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {key_over}"},
                json={"messages": [{"role": "user", "content": "Hi"}]},
            )
    finally:
        app.dependency_overrides.pop(get_router, None)

    assert ok_resp.status_code == 200
    assert blocked_resp.status_code == 429
    assert blocked_resp.json()["error"]["code"] == "budget_exceeded"


async def test_admin_prices_usage_and_summary_endpoints(
    db_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "admin_api_key", SecretStr("admin-secret"))
    admin_headers = {"Authorization": "Bearer admin-secret"}

    now = datetime.now(timezone.utc)
    async with db_session_factory() as session:
        t1 = Tenant(name="big-spender")
        t2 = Tenant(name="high-volume")
        session.add_all([t1, t2])
        await session.flush()

        session.add_all(
            [
                UsageLog(
                    created_at=now,
                    request_id="s1",
                    tenant_id=t1.id,
                    provider="gemini",
                    model="m1",
                    status=200,
                    latency_ms=100.0,
                    prompt_tokens=1000,
                    completion_tokens=500,
                    total_tokens=1500,
                    usage_source="estimated",
                    cost_usd=Decimal("5.000000"),
                    stream=True,
                    fallback_used=False,
                ),
                UsageLog(
                    created_at=now,
                    request_id="s2",
                    tenant_id=t2.id,
                    provider="ollama",
                    model="llama3.2:1b",
                    status=200,
                    latency_ms=50.0,
                    prompt_tokens=100,
                    completion_tokens=50,
                    total_tokens=150,
                    usage_source="provider",
                    cost_usd=Decimal("0.000000"),
                    stream=False,
                    fallback_used=True,
                ),
                UsageLog(
                    created_at=now,
                    request_id="s3",
                    tenant_id=t2.id,
                    provider=None,
                    model=None,
                    status=503,
                    latency_ms=200.0,
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    usage_source=None,
                    cost_usd=None,
                    stream=False,
                    fallback_used=False,
                ),
            ]
        )
        await session.commit()
        t1_id = t1.id

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        price_resp = await client.put(
            "/admin/prices",
            headers=admin_headers,
            json={
                "provider": "gemini",
                "model": "gemini-3.5-flash-lite",
                "input_per_million": 0.15,
                "output_per_million": 0.60,
            },
        )
        assert price_resp.status_code == 200
        assert Decimal(price_resp.json()["input_per_million"]) == Decimal("0.15")

        budget_patch = await client.patch(
            f"/admin/tenants/{t1_id}/limits",
            headers=admin_headers,
            json={"monthly_budget_usd": 42.5},
        )
        assert budget_patch.status_code == 200
        assert Decimal(budget_patch.json()["monthly_budget_usd"]) == Decimal("42.5")

        t_usage = await client.get(
            f"/admin/tenants/{t1_id}/usage?days=30", headers=admin_headers
        )
        assert t_usage.status_code == 200
        day_row = t_usage.json()["daily"][0]
        assert day_row["cost_usd"] == 5.0
        assert day_row["estimated_count"] == 1

        summary = await client.get(
            "/admin/usage/summary?days=7", headers=admin_headers
        )
        assert summary.status_code == 200
        s_body = summary.json()
        assert s_body["total_requests"] == 3
        assert s_body["total_cost_usd"] == 5.0
        assert s_body["p95_latency_ms"] == 190.0
        assert s_body["error_rate"] == round(1 / 3, 4)
        assert s_body["fallback_rate"] == round(1 / 3, 4)
        assert s_body["top_tenants_by_cost"][0]["tenant_name"] == "big-spender"
        assert s_body["top_tenants_by_requests"][0]["tenant_name"] == "high-volume"
