from collections.abc import AsyncIterator
import logging
import time

from fastapi.testclient import TestClient
import httpx
from pydantic import SecretStr
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth import generate_api_key, hash_api_key
from app.config import Settings, settings
from app.main import app, get_router
from app.models import ApiKey, Tenant
from app.providers.base import Provider
from app.router import Router
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ChatUsage,
)
from app.usage import flush_background_tasks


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
        app.dependency_overrides.pop(get_router, None)


async def test_missing_key_returns_401(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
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


async def test_unknown_key_returns_401_and_never_logs_secret(
    db_session_factory: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
) -> None:
    wrong_key = "gw_wrong-secret-xyz-999"

    with caplog.at_level(logging.INFO, logger="llm_gateway"):
        response = await _post_chat(headers={"Authorization": f"Bearer {wrong_key}"})

    assert response.status_code == 401
    assert wrong_key not in caplog.text
    assert "Authorization" not in caplog.text


async def test_revoked_and_disabled_and_unknown_keys_return_identical_401(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    active_raw, active_prefix, active_hash = generate_api_key()
    revoked_raw, revoked_prefix, revoked_hash = generate_api_key()
    disabled_raw, disabled_prefix, disabled_hash = generate_api_key()

    async with db_session_factory() as session:
        enabled_tenant = Tenant(name="enabled-co")
        disabled_tenant = Tenant(name="disabled-co")
        session.add_all([enabled_tenant, disabled_tenant])
        await session.flush()

        session.add_all(
            [
                ApiKey(
                    tenant_id=enabled_tenant.id,
                    key_prefix=active_prefix,
                    key_hash=active_hash,
                    label="active",
                ),
                ApiKey(
                    tenant_id=enabled_tenant.id,
                    key_prefix=revoked_prefix,
                    key_hash=revoked_hash,
                    label="revoked",
                ),
                ApiKey(
                    tenant_id=disabled_tenant.id,
                    key_prefix=disabled_prefix,
                    key_hash=disabled_hash,
                    label="tenant-disabled",
                ),
            ]
        )
        await session.commit()

    # Unknown key
    resp_unknown = await _post_chat(
        headers={"Authorization": "Bearer gw_unknown-key-12345"}
    )

    # Revoke key directly and test immediately
    async with db_session_factory() as session:
        key_row = (
            await session.execute(select(ApiKey).where(ApiKey.key_hash == revoked_hash))
        ).scalar_one()
        from app.models import utcnow

        key_row.revoked_at = utcnow()
        await session.commit()

    resp_revoked = await _post_chat(headers={"Authorization": f"Bearer {revoked_raw}"})

    # Disable tenant directly and test immediately
    async with db_session_factory() as session:
        tenant_row = (
            await session.execute(select(Tenant).where(Tenant.name == "disabled-co"))
        ).scalar_one()
        from app.models import utcnow

        tenant_row.disabled_at = utcnow()
        await session.commit()

    resp_disabled = await _post_chat(
        headers={"Authorization": f"Bearer {disabled_raw}"}
    )

    # Active key still works
    resp_active = await _post_chat(headers={"Authorization": f"Bearer {active_raw}"})
    assert resp_active.status_code == 200

    assert resp_unknown.status_code == 401
    assert resp_revoked.status_code == 401
    assert resp_disabled.status_code == 401
    assert resp_unknown.json() == resp_revoked.json() == resp_disabled.json()


async def test_health_and_root_stay_public(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        health_resp = await client.get("/health")
        root_resp = await client.get("/")

    assert health_resp.status_code == 200
    assert root_resp.status_code == 200


async def test_legacy_shared_key_only_works_when_flag_enabled(
    db_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "legacy-shared-secret"
    monkeypatch.setattr(settings, "gateway_api_key", SecretStr(secret))

    # Default false -> rejected
    monkeypatch.setattr(settings, "legacy_shared_key_enabled", False)
    denied = await _post_chat(headers={"Authorization": f"Bearer {secret}"})
    assert denied.status_code == 401

    # Explicitly enabled -> accepted
    monkeypatch.setattr(settings, "legacy_shared_key_enabled", True)
    allowed = await _post_chat(headers={"Authorization": f"Bearer {secret}"})
    assert allowed.status_code == 200


def test_startup_logs_warning_when_legacy_shared_key_enabled(
    db_session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(settings, "legacy_shared_key_enabled", True)
    monkeypatch.setattr(settings, "gateway_api_key", SecretStr("legacy-shared-secret"))

    with caplog.at_level(logging.WARNING, logger="llm_gateway"):
        with TestClient(app):
            pass

    assert "LEGACY_SHARED_KEY_ENABLED=true" in caplog.text


async def test_last_used_at_debounced_once_per_minute(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> None:
    raw_key, prefix, key_hash = generate_api_key()
    async with db_session_factory() as session:
        tenant = Tenant(name="debounce-tenant")
        session.add(tenant)
        await session.flush()
        api_key = ApiKey(
            tenant_id=tenant.id,
            key_prefix=prefix,
            key_hash=key_hash,
            label="debounced",
        )
        session.add(api_key)
        await session.commit()
        key_id = api_key.id

    resp1 = await _post_chat(headers={"Authorization": f"Bearer {raw_key}"})
    assert resp1.status_code == 200
    await flush_background_tasks(app)

    async with db_session_factory() as session:
        first_ts = (await session.get(ApiKey, key_id)).last_used_at  # type: ignore[union-attr]
    assert first_ts is not None

    # Second immediate request must not overwrite last_used_at
    resp2 = await _post_chat(headers={"Authorization": f"Bearer {raw_key}"})
    assert resp2.status_code == 200
    await flush_background_tasks(app)

    async with db_session_factory() as session:
        second_ts = (await session.get(ApiKey, key_id)).last_used_at  # type: ignore[union-attr]
    assert second_ts == first_ts


def test_blank_secrets_normalize_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GATEWAY_API_KEY", "   ")
    monkeypatch.setenv("ADMIN_API_KEY", "   ")
    cfg = Settings(_env_file=None)
    assert cfg.gateway_api_key is None
    assert cfg.admin_api_key is None
    assert cfg.legacy_shared_key_enabled is False
    assert hash_api_key("gw_test") != "gw_test"
