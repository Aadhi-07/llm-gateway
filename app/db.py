from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import settings


class Base(DeclarativeBase):
    """Shared SQLAlchemy declarative base for all gateway ORM models."""


def create_engine_and_session_factory(
    database_url: str,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Build a lightweight async engine and session factory.

    WHY small pool settings:
    WSL dev machines have ~3.5 GB RAM; keeping pool_size=5 avoids idle Postgres
    backend processes consuming unnecessary memory.
    """
    engine_kwargs: dict[str, object] = {"pool_pre_ping": True}
    if not database_url.startswith("sqlite"):
        engine_kwargs["pool_size"] = 5
        engine_kwargs["max_overflow"] = 5
    engine = create_async_engine(database_url, **engine_kwargs)
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    return engine, session_factory


def get_session_factory(request: Request) -> async_sessionmaker[AsyncSession]:
    """Return the app's session factory, initializing lazily if lifespan was skipped."""
    factory: async_sessionmaker[AsyncSession] | None = getattr(
        request.app.state, "session_factory", None
    )
    if factory is None:
        engine, factory = create_engine_and_session_factory(settings.database_url)
        request.app.state.db_engine = engine
        request.app.state.session_factory = factory
    return factory


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield an AsyncSession per request for FastAPI dependencies."""
    factory = get_session_factory(request)
    async with factory() as session:
        yield session
