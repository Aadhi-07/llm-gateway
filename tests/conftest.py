from collections.abc import AsyncIterator
import os
from pathlib import Path
import uuid

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

# Set deterministic test env vars before app.config is imported so unit tests
# never depend on a real .env file or leak real credentials.
if not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = "test-dummy-gemini-key"
os.environ["GATEWAY_API_KEY"] = ""
os.environ["ADMIN_API_KEY"] = ""
os.environ["LEGACY_SHARED_KEY_ENABLED"] = "false"

from app.auth import AuthContext, require_api_key  # noqa: E402
from app.config import settings  # noqa: E402
from app.db import Base, create_engine_and_session_factory  # noqa: E402
from app import models as _models  # noqa: E402, F401
from app.main import app  # noqa: E402
from app.ratelimit import create_redis_client  # noqa: E402
from app.usage import flush_background_tasks  # noqa: E402
from tests.fake_redis import FakeRedis  # noqa: E402


@pytest.fixture
async def db_session_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Provide an isolated async DB session factory per test.

    Uses real Postgres when TEST_DATABASE_URL is set; otherwise falls back to a
    per-test aiosqlite file. SQLite differences: UUIDs store as CHAR(32),
    usage_logs.id maps BIGSERIAL -> INTEGER, and /usage falls back to Python
    aggregation with the same percentile_cont(0.95) formula.
    """
    test_db_url = os.environ.get("TEST_DATABASE_URL")
    if test_db_url:
        db_url = test_db_url
    else:
        db_file = tmp_path / "test_gateway.sqlite3"
        db_url = f"sqlite+aiosqlite:///{db_file}"

    monkeypatch.setattr(settings, "database_url", db_url)
    engine, session_factory = create_engine_and_session_factory(db_url)

    async with engine.begin() as conn:
        if test_db_url:
            await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)

    test_redis_url = os.environ.get("TEST_REDIS_URL")
    if test_redis_url:
        monkeypatch.setattr(settings, "redis_url", test_redis_url)
        redis_client = create_redis_client(
            test_redis_url, settings.redis_timeout_seconds
        )
        await redis_client.flushdb()
    else:
        redis_client = FakeRedis()

    app.state.db_engine = engine
    app.state.session_factory = session_factory
    app.state.redis_client = redis_client
    app.state.background_tasks = set()
    app.state.last_used_seen = {}

    try:
        yield session_factory
    finally:
        await flush_background_tasks(app)
        await redis_client.aclose()
        await engine.dispose()
        app.state.db_engine = None
        app.state.session_factory = None
        app.state.redis_client = None
        app.state.last_used_seen = {}


@pytest.fixture
async def bypass_v1_auth(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[None]:
    """Bypass /v1 bearer auth in unit tests focused on routing/providers/logging."""

    async def _fake_auth() -> AuthContext:
        return AuthContext(tenant_id=None, api_key_id=None)

    app.dependency_overrides[require_api_key] = _fake_auth
    try:
        yield
    finally:
        app.dependency_overrides.pop(require_api_key, None)


@pytest.fixture
def dummy_uuid() -> uuid.UUID:
    return uuid.uuid4()
