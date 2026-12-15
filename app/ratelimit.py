import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import math
import time
from typing import Annotated, Any
import uuid

from fastapi import Depends, Request
from redis.asyncio import Redis
from redis.asyncio import from_url as redis_from_url
from redis.exceptions import RedisError

from app.auth import AuthContext, require_api_key
from app.config import settings
from app.db import get_session_factory
from app.logging_config import request_id_ctx
from app.rollup import get_tenant_monthly_spend
from app.usage import schedule_usage_log

logger = logging.getLogger("llm_gateway")

_DAILY_QUOTA_TTL_SECONDS = 48 * 3600

# WHY one atomic Lua script for the token bucket:
# Reading tokens, computing elapsed refill via Redis's own TIME, decrementing,
# and writing back in a single script avoids race conditions across concurrent
# requests and keeps multi-instance gateways synchronized on one clock.
TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = capacity / 60.0

local t = redis.call('TIME')
local now = tonumber(t[1]) + (tonumber(t[2]) / 1000000.0)

local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1])
local last_ts = tonumber(data[2])

if tokens == nil or last_ts == nil then
  tokens = capacity
  last_ts = now
else
  local elapsed = math.max(0, now - last_ts)
  tokens = math.min(capacity, tokens + (elapsed * refill_rate))
  last_ts = now
end

local allowed = 0
local retry_after = 0.0
if tokens >= 1.0 then
  tokens = tokens - 1.0
  allowed = 1
else
  retry_after = (1.0 - tokens) / refill_rate
end

redis.call('HSET', key, 'tokens', tostring(tokens), 'ts', tostring(last_ts))
local ttl = math.max(120, math.ceil((capacity / refill_rate) * 2))
redis.call('EXPIRE', key, ttl)

local remaining = math.max(0, math.floor(tokens))
local reset_seconds = math.max(0, math.ceil((capacity - tokens) / refill_rate))
return {allowed, remaining, reset_seconds, tostring(retry_after), tostring(math.floor(now))}
"""

# WHY a Lua check-and-increment for the daily quota:
# Rejected requests must never consume daily quota, and EXPIRE must be set
# atomically when the day's key is first created.
DAILY_QUOTA_LUA = """
local key = KEYS[1]
local limit = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])

local current = tonumber(redis.call('GET', key) or '0')
if current >= limit then
  return {0, 0}
end

local updated = redis.call('INCR', key)
if updated == 1 then
  redis.call('EXPIRE', key, ttl)
end
return {1, math.max(0, limit - updated)}
"""


class RateLimitError(Exception):
    """Raised when concurrency, RPM, or daily quota is exceeded (maps to 429)."""

    def __init__(
        self,
        *,
        message: str,
        code: str,
        retry_after: int,
        headers: dict[str, str],
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.retry_after = retry_after
        self.headers = headers


class RateLimiterUnavailableError(Exception):
    """Raised when Redis fails in RATE_LIMIT_FAIL_MODE=closed mode (maps to 503)."""


@dataclass(slots=True)
class RateLimitLease:
    """Tracks rate-limit headers and an acquired Redis concurrency slot."""

    headers: dict[str, str] = field(default_factory=dict)
    transferred_to_stream: bool = False
    _redis: Any = None
    _conc_key: str | None = None
    _timeout: float = 0.2
    _released: bool = False

    async def release(self) -> None:
        """Release the concurrency slot at most once, ignoring Redis errors."""
        if self._released or self._redis is None or self._conc_key is None:
            self._released = True
            return
        self._released = True
        await _release_concurrency_slot(self._redis, self._conc_key, self._timeout)


def create_redis_client(redis_url: str, timeout_seconds: float) -> Redis:
    """Create a lightweight async Redis client with short socket timeouts."""
    return redis_from_url(
        redis_url,
        encoding="utf-8",
        decode_responses=True,
        socket_connect_timeout=timeout_seconds,
        socket_timeout=timeout_seconds,
    )


def get_redis_client(request: Request) -> Any:
    """Return the shared Redis client from app.state, initializing lazily if needed."""
    client = getattr(request.app.state, "redis_client", None)
    if client is None:
        client = create_redis_client(
            settings.redis_url, settings.redis_timeout_seconds
        )
        request.app.state.redis_client = client
    return client


async def _run_redis(coro: Any, timeout_seconds: float) -> Any:
    return await asyncio.wait_for(coro, timeout=timeout_seconds)


async def _release_concurrency_slot(
    redis_client: Any, conc_key: str, timeout_seconds: float
) -> None:
    try:
        new_val = await _run_redis(redis_client.decr(conc_key), timeout_seconds)
        if int(new_val) <= 0:
            await _run_redis(redis_client.delete(conc_key), timeout_seconds)
    except Exception as exc:
        logger.warning(
            "Failed to release concurrency slot (%s): %s", type(exc).__name__, exc
        )


def _build_headers(
    *,
    rpm_limit: int,
    remaining: int,
    reset_seconds: int,
    quota_remaining: int,
) -> dict[str, str]:
    return {
        "X-RateLimit-Limit": str(rpm_limit),
        "X-RateLimit-Remaining": str(max(0, remaining)),
        "X-RateLimit-Reset": str(max(0, reset_seconds)),
        "X-Quota-Remaining-Day": str(max(0, quota_remaining)),
    }


def _utc_day_and_reset(now_unix: int) -> tuple[str, int]:
    now_dt = datetime.fromtimestamp(now_unix, tz=timezone.utc)
    next_midnight = now_dt.replace(
        hour=0, minute=0, second=0, microsecond=0
    ).timestamp() + 86400
    seconds_until_reset = max(1, math.ceil(next_midnight - now_unix))
    return now_dt.date().isoformat(), seconds_until_reset


def _conc_safety_ttl() -> int:
    # Longer than total request timeout so active slow streams don't expire,
    # yet bounded so crashed workers cannot lock a tenant forever.
    return max(int(settings.total_timeout_seconds) + 30, 120)


async def _peek_quota_remaining(
    redis_client: Any, tenant_id: uuid.UUID, daily_quota: int, now_unix: int, timeout: float
) -> int:
    utc_day, _ = _utc_day_and_reset(now_unix)
    raw = await _run_redis(
        redis_client.get(f"rl:quota:{tenant_id}:{utc_day}"), timeout
    )
    used = int(raw or 0)
    return max(0, daily_quota - used)


async def _acquire_limits(
    *,
    redis_client: Any,
    tenant_id: uuid.UUID,
    rpm_limit: int,
    daily_quota: int,
    max_concurrent: int,
    timeout: float,
) -> tuple[RateLimitLease, tuple[str, str, int, str] | None]:
    """Run concurrency -> token bucket -> daily quota checks in order.

    Returns (lease, rejection_info_or_none) where rejection_info is
    (which_limit, code, retry_after, message).
    """
    conc_key = f"rl:conc:{tenant_id}"
    bucket_key = f"rl:bucket:{tenant_id}"
    safety_ttl = _conc_safety_ttl()

    # 1. Concurrency cap (INCR + safety TTL)
    current_conc = int(await _run_redis(redis_client.incr(conc_key), timeout))
    await _run_redis(redis_client.expire(conc_key, safety_ttl), timeout)

    if current_conc > max_concurrent:
        await _release_concurrency_slot(redis_client, conc_key, timeout)
        now_unix = int(time.time())
        try:
            quota_rem = await _peek_quota_remaining(
                redis_client, tenant_id, daily_quota, now_unix, timeout
            )
        except Exception:
            quota_rem = daily_quota
        headers = _build_headers(
            rpm_limit=rpm_limit,
            remaining=rpm_limit,
            reset_seconds=0,
            quota_remaining=quota_rem,
        )
        return RateLimitLease(headers=headers), (
            "concurrency",
            "too_many_concurrent_requests",
            1,
            "Too many concurrent requests for this tenant.",
        )

    # From this point on, concurrency slot is held and must be released on rejection.
    lease = RateLimitLease(
        _redis=redis_client,
        _conc_key=conc_key,
        _timeout=timeout,
    )

    try:
        # 2. Per-tenant RPM token bucket (atomic Lua script using Redis TIME)
        bucket_res = await _run_redis(
            redis_client.eval(
                TOKEN_BUCKET_LUA,
                1,
                bucket_key,
                str(rpm_limit),
            ),
            timeout,
        )
        allowed = int(bucket_res[0]) == 1
        remaining = int(bucket_res[1])
        reset_seconds = int(bucket_res[2])
        retry_after_float = float(bucket_res[3])
        now_unix = int(bucket_res[4])

        if not allowed:
            await lease.release()
            quota_rem = await _peek_quota_remaining(
                redis_client, tenant_id, daily_quota, now_unix, timeout
            )
            retry_after = max(1, math.ceil(retry_after_float))
            headers = _build_headers(
                rpm_limit=rpm_limit,
                remaining=remaining,
                reset_seconds=reset_seconds,
                quota_remaining=quota_rem,
            )
            return RateLimitLease(headers=headers), (
                "rate",
                "rate_limit_exceeded",
                retry_after,
                "Rate limit exceeded. Please retry later.",
            )

        # 3. Daily request quota (48h expiry, keyed by tenant + UTC date)
        utc_day, midnight_reset = _utc_day_and_reset(now_unix)
        quota_key = f"rl:quota:{tenant_id}:{utc_day}"
        quota_res = await _run_redis(
            redis_client.eval(
                DAILY_QUOTA_LUA,
                1,
                quota_key,
                str(daily_quota),
                str(_DAILY_QUOTA_TTL_SECONDS),
            ),
            timeout,
        )
        quota_allowed = int(quota_res[0]) == 1
        quota_remaining = int(quota_res[1])

        headers = _build_headers(
            rpm_limit=rpm_limit,
            remaining=remaining,
            reset_seconds=reset_seconds,
            quota_remaining=quota_remaining,
        )
        lease.headers = headers

        if not quota_allowed:
            await lease.release()
            return RateLimitLease(headers=headers), (
                "daily_quota",
                "quota_exceeded",
                midnight_reset,
                "Daily request quota exceeded.",
            )

        return lease, None
    except BaseException:
        await lease.release()
        raise


def _seconds_until_next_utc_month() -> int:
    now = datetime.now(timezone.utc)
    if now.month == 12:
        next_month = now.replace(
            year=now.year + 1, month=1, day=1, hour=0, minute=0, second=0, microsecond=0
        )
    else:
        next_month = now.replace(
            month=now.month + 1, day=1, hour=0, minute=0, second=0, microsecond=0
        )
    return max(1, math.ceil((next_month - now).total_seconds()))


def _emit_rate_limited_and_raise(
    request: Request,
    *,
    auth: AuthContext,
    started: float,
    which_limit: str,
    code: str,
    retry_after: int,
    message: str,
    headers: dict[str, str],
) -> None:
    request_id = request_id_ctx.get() or str(uuid.uuid4())
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    logger.info(
        "request_id=%s tenant_id=%s limit=%s retry_after=%d",
        request_id,
        auth.tenant_id,
        which_limit,
        retry_after,
        extra={
            "event": "rate_limited",
            "request_id": request_id,
            "tenant_id": str(auth.tenant_id),
            "limit": which_limit,
            "retry_after": retry_after,
        },
    )
    schedule_usage_log(
        request.app,
        request_id=request_id,
        tenant_id=auth.tenant_id,
        api_key_id=auth.api_key_id,
        provider=None,
        model=None,
        status=429,
        latency_ms=latency_ms,
        stream=False,
        fallback_used=False,
    )
    raise RateLimitError(
        message=message,
        code=code,
        retry_after=retry_after,
        headers=headers,
    )


async def enforce_rate_limits(
    request: Request,
    auth: Annotated[AuthContext, Depends(require_api_key)],
    redis_client: Annotated[Any, Depends(get_redis_client)],
) -> AsyncIterator[RateLimitLease]:
    """FastAPI dependency enforcing budget, concurrency, RPM, and daily quota."""
    started = time.perf_counter()
    rpm_limit = auth.rpm_limit or settings.default_rpm_limit
    daily_quota = auth.daily_request_quota or settings.default_daily_request_quota
    max_concurrent = auth.max_concurrent or settings.default_max_concurrent

    # Legacy shared key or bypassed auth in unit tests has no tenant_id.
    if auth.tenant_id is None:
        headers = _build_headers(
            rpm_limit=rpm_limit,
            remaining=rpm_limit,
            reset_seconds=0,
            quota_remaining=daily_quota,
        )
        request.state.rate_limit_headers = headers
        yield RateLimitLease(headers=headers)
        return

    # Check monthly budget guardrail before consuming Redis daily quota.
    if auth.monthly_budget_usd is not None:
        try:
            factory = get_session_factory(request)
            async with factory() as session:
                monthly_spend = await get_tenant_monthly_spend(
                    session, auth.tenant_id
                )
        except Exception as exc:
            logger.warning(
                "Monthly budget lookup failed (%s); failing open: %s",
                type(exc).__name__,
                exc,
            )
        else:
            if monthly_spend >= auth.monthly_budget_usd:
                headers = _build_headers(
                    rpm_limit=rpm_limit,
                    remaining=rpm_limit,
                    reset_seconds=0,
                    quota_remaining=daily_quota,
                )
                request.state.rate_limit_headers = headers
                _emit_rate_limited_and_raise(
                    request,
                    auth=auth,
                    started=started,
                    which_limit="monthly_budget",
                    code="budget_exceeded",
                    retry_after=_seconds_until_next_utc_month(),
                    message="Monthly spend budget exceeded.",
                    headers=headers,
                )

    try:
        lease, rejection = await _acquire_limits(
            redis_client=redis_client,
            tenant_id=auth.tenant_id,
            rpm_limit=rpm_limit,
            daily_quota=daily_quota,
            max_concurrent=max_concurrent,
            timeout=settings.redis_timeout_seconds,
        )
    except (RedisError, TimeoutError, OSError) as exc:
        logger.warning(
            "Redis rate limit check failed (%s); fail_mode=%s: %s",
            type(exc).__name__,
            settings.rate_limit_fail_mode,
            exc,
        )
        if settings.rate_limit_fail_mode == "closed":
            raise RateLimiterUnavailableError() from exc

        headers = _build_headers(
            rpm_limit=rpm_limit,
            remaining=rpm_limit,
            reset_seconds=0,
            quota_remaining=daily_quota,
        )
        request.state.rate_limit_headers = headers
        yield RateLimitLease(headers=headers)
        return

    request.state.rate_limit_headers = lease.headers

    if rejection is not None:
        which_limit, code, retry_after, message = rejection
        _emit_rate_limited_and_raise(
            request,
            auth=auth,
            started=started,
            which_limit=which_limit,
            code=code,
            retry_after=retry_after,
            message=message,
            headers=lease.headers,
        )

    try:
        yield lease
    finally:
        if not lease.transferred_to_stream:
            await lease.release()
