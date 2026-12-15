from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import hmac
import logging
import secrets
import time
from typing import Annotated
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import get_db_session, get_session_factory
from app.logging_config import api_key_id_ctx, tenant_id_ctx
from app.models import ApiKey, Tenant, utcnow
from app.usage import spawn_background_task

logger = logging.getLogger("llm_gateway")

KEY_PREFIX = "gw_"
KEY_DISPLAY_PREFIX_LEN = 8
_LAST_USED_DEBOUNCE_SECONDS = 60.0
_DUMMY_HASH = "0" * 64


class GatewayAuthError(Exception):
    """Raised when Bearer authentication fails; maps to an OpenAI-style 401."""


@dataclass(frozen=True, slots=True)
class AuthContext:
    """Authenticated tenant/key identity and effective limit overrides."""

    tenant_id: uuid.UUID | None
    api_key_id: uuid.UUID | None
    rpm_limit: int | None = None
    daily_request_quota: int | None = None
    max_concurrent: int | None = None
    monthly_budget_usd: Decimal | None = None


def generate_api_key() -> tuple[str, str, str]:
    """Generate a new API key and return (full_key, key_prefix, sha256_hex_hash).

    WHY SHA-256 instead of bcrypt/argon2:
    Keys have 256 bits of CSPRNG entropy (secrets.token_urlsafe(32)), so offline
    brute-force is infeasible and a fast SHA-256 lookup keeps per-request auth
    latency negligible.
    """
    raw_key = f"{KEY_PREFIX}{secrets.token_urlsafe(32)}"
    return raw_key, raw_key[:KEY_DISPLAY_PREFIX_LEN], hash_api_key(raw_key)


def hash_api_key(raw_key: str) -> str:
    """Return the hex-encoded SHA-256 hash of a raw API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def extract_bearer_token(request: Request) -> str | None:
    """Extract the Bearer token from the Authorization header, or None."""
    auth_header = request.headers.get("Authorization") or ""
    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    stripped = token.strip()
    return stripped or None


async def _update_last_used_at(
    app: FastAPI, key_id: uuid.UUID, used_at: datetime
) -> None:
    """Update api_keys.last_used_at in the background without failing requests."""
    try:
        factory = getattr(app.state, "session_factory", None)
        if factory is None:
            return
        async with factory() as session:
            await session.execute(
                update(ApiKey).where(ApiKey.id == key_id).values(last_used_at=used_at)
            )
            await session.commit()
    except Exception as exc:
        logger.warning("Failed to update api_keys.last_used_at: %s", exc)


def _maybe_schedule_last_used_update(
    request: Request, key_id: uuid.UUID, db_last_used_at: datetime | None
) -> None:
    """Debounce last_used_at writes to at most once per minute per key."""
    seen: dict[uuid.UUID, float] | None = getattr(
        request.app.state, "last_used_seen", None
    )
    if seen is None:
        seen = {}
        request.app.state.last_used_seen = seen

    now_mono = time.monotonic()
    last_mono = seen.get(key_id)
    if last_mono is not None and (now_mono - last_mono) < _LAST_USED_DEBOUNCE_SECONDS:
        return

    now_utc = utcnow()
    if last_mono is None and db_last_used_at is not None:
        normalized_db_ts = (
            db_last_used_at.replace(tzinfo=timezone.utc)
            if db_last_used_at.tzinfo is None
            else db_last_used_at
        )
        elapsed = (now_utc - normalized_db_ts).total_seconds()
        if elapsed < _LAST_USED_DEBOUNCE_SECONDS:
            seen[key_id] = now_mono - max(elapsed, 0.0)
            return

    if len(seen) > 10_000:
        seen.clear()
    seen[key_id] = now_mono

    get_session_factory(request)
    spawn_background_task(
        request.app, _update_last_used_at(request.app, key_id, now_utc)
    )


async def require_api_key(
    request: Request,
    session: Annotated[AsyncSession, Depends(get_db_session)],
) -> AuthContext:
    """Authenticate /v1/* requests against Postgres per-tenant keys (or legacy key)."""
    token = extract_bearer_token(request)
    if token is None:
        raise GatewayAuthError()

    if settings.legacy_shared_key_enabled and settings.gateway_api_key is not None:
        expected_legacy = settings.gateway_api_key.get_secret_value()
        if hmac.compare_digest(
            token.encode("utf-8"), expected_legacy.encode("utf-8")
        ):
            request.state.tenant_id = None
            request.state.api_key_id = None
            return AuthContext(tenant_id=None, api_key_id=None)

    presented_hash = hash_api_key(token)
    stmt = (
        select(ApiKey, Tenant)
        .join(Tenant, ApiKey.tenant_id == Tenant.id)
        .where(
            ApiKey.key_hash == presented_hash,
            ApiKey.revoked_at.is_(None),
            Tenant.disabled_at.is_(None),
        )
    )
    row = (await session.execute(stmt)).first()
    api_key = row[0] if row is not None else None
    tenant = row[1] if row is not None else None

    expected_hash = api_key.key_hash if api_key is not None else _DUMMY_HASH
    hashes_match = hmac.compare_digest(
        presented_hash.encode("utf-8"), expected_hash.encode("utf-8")
    )
    if api_key is None or tenant is None or not hashes_match:
        raise GatewayAuthError()

    request.state.tenant_id = api_key.tenant_id
    request.state.api_key_id = api_key.id
    tenant_id_ctx.set(str(api_key.tenant_id))
    api_key_id_ctx.set(str(api_key.id))

    _maybe_schedule_last_used_update(request, api_key.id, api_key.last_used_at)
    return AuthContext(
        tenant_id=api_key.tenant_id,
        api_key_id=api_key.id,
        rpm_limit=tenant.rpm_limit,
        daily_request_quota=tenant.daily_request_quota,
        max_concurrent=tenant.max_concurrent,
        monthly_budget_usd=tenant.monthly_budget_usd,
    )


async def require_admin_key(request: Request) -> None:
    """Protect /admin/* endpoints with ADMIN_API_KEY; return 404 when unset."""
    if settings.admin_api_key is None:
        raise HTTPException(status_code=404, detail="Not found")

    token = extract_bearer_token(request)
    expected = settings.admin_api_key.get_secret_value()
    if token is None or not hmac.compare_digest(
        token.encode("utf-8"), expected.encode("utf-8")
    ):
        raise GatewayAuthError()
