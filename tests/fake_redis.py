from collections.abc import Callable
import math
import time
from typing import Any

from app.ratelimit import DAILY_QUOTA_LUA, TOKEN_BUCKET_LUA


class FakeRedis:
    """In-memory async Redis double supporting Lua token-bucket and quota scripts.

    Allows unit tests to advance a fake clock deterministically without sleeping
    or requiring a running Redis daemon.
    """

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.time
        self._kv: dict[str, str] = {}
        self._hashes: dict[str, dict[str, str]] = {}
        self._expires_at: dict[str, float] = {}

    def _purge_if_expired(self, key: str) -> None:
        exp = self._expires_at.get(key)
        if exp is not None and self._clock() >= exp:
            self._kv.pop(key, None)
            self._hashes.pop(key, None)
            self._expires_at.pop(key, None)

    async def get(self, key: str) -> str | None:
        self._purge_if_expired(key)
        return self._kv.get(key)

    async def incr(self, key: str) -> int:
        self._purge_if_expired(key)
        val = int(self._kv.get(key, "0")) + 1
        self._kv[key] = str(val)
        return val

    async def decr(self, key: str) -> int:
        self._purge_if_expired(key)
        val = int(self._kv.get(key, "0")) - 1
        self._kv[key] = str(val)
        return val

    async def expire(self, key: str, ttl: int) -> bool:
        self._purge_if_expired(key)
        if key in self._kv or key in self._hashes:
            self._expires_at[key] = self._clock() + ttl
            return True
        return False

    async def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            existed = key in self._kv or key in self._hashes
            self._kv.pop(key, None)
            self._hashes.pop(key, None)
            self._expires_at.pop(key, None)
            if existed:
                removed += 1
        return removed

    async def ttl(self, key: str) -> int:
        self._purge_if_expired(key)
        if key not in self._kv and key not in self._hashes:
            return -2
        exp = self._expires_at.get(key)
        if exp is None:
            return -1
        return max(0, math.ceil(exp - self._clock()))

    async def eval(self, script: str, numkeys: int, *keys_and_args: str) -> list[Any]:
        keys = keys_and_args[:numkeys]
        args = keys_and_args[numkeys:]

        if script == TOKEN_BUCKET_LUA:
            key = keys[0]
            capacity = float(args[0])
            refill_rate = capacity / 60.0
            now = float(self._clock())
            self._purge_if_expired(key)
            bucket = self._hashes.get(key)
            if bucket is None:
                tokens = capacity
                last_ts = now
            else:
                tokens = float(bucket["tokens"])
                last_ts = float(bucket["ts"])
                elapsed = max(0.0, now - last_ts)
                tokens = min(capacity, tokens + elapsed * refill_rate)
                last_ts = now

            allowed = 0
            retry_after = 0.0
            if tokens >= 1.0:
                tokens -= 1.0
                allowed = 1
            else:
                retry_after = (1.0 - tokens) / refill_rate

            self._hashes[key] = {"tokens": str(tokens), "ts": str(last_ts)}
            ttl_sec = max(120, math.ceil((capacity / refill_rate) * 2))
            self._expires_at[key] = now + ttl_sec
            remaining = max(0, math.floor(tokens))
            reset_seconds = max(0, math.ceil((capacity - tokens) / refill_rate))
            return [
                allowed,
                remaining,
                reset_seconds,
                str(retry_after),
                str(math.floor(now)),
            ]

        if script == DAILY_QUOTA_LUA:
            key = keys[0]
            limit = int(args[0])
            ttl_sec = int(args[1])
            self._purge_if_expired(key)
            current = int(self._kv.get(key, "0"))
            if current >= limit:
                return [0, 0]
            updated = current + 1
            self._kv[key] = str(updated)
            if updated == 1:
                self._expires_at[key] = self._clock() + ttl_sec
            return [1, max(0, limit - updated)]

        raise NotImplementedError("Unsupported Lua script in FakeRedis")

    async def flushdb(self) -> None:
        self._kv.clear()
        self._hashes.clear()
        self._expires_at.clear()

    async def aclose(self) -> None:
        return None
