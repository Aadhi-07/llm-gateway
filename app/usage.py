import asyncio
from collections.abc import Coroutine
import logging
from typing import Any
import uuid

from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.db import create_engine_and_session_factory
from app.models import UsageLog, utcnow
from app.pricing import calculate_cost

logger = logging.getLogger("llm_gateway")


def _get_or_init_session_factory(app: FastAPI) -> async_sessionmaker[AsyncSession]:
    factory: async_sessionmaker[AsyncSession] | None = getattr(
        app.state, "session_factory", None
    )
    if factory is None:
        engine, factory = create_engine_and_session_factory(settings.database_url)
        app.state.db_engine = engine
        app.state.session_factory = factory
    return factory


def spawn_background_task(app: FastAPI, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
    """Schedule a background coroutine and track it on app.state so it isn't GC'd."""
    tasks: set[asyncio.Task[None]] | None = getattr(app.state, "background_tasks", None)
    if tasks is None:
        tasks = set()
        app.state.background_tasks = tasks
    task = asyncio.create_task(coro)
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return task


async def flush_background_tasks(app: FastAPI) -> None:
    """Await all pending background tasks (used during shutdown and tests)."""
    while True:
        tasks: set[asyncio.Task[None]] | None = getattr(
            app.state, "background_tasks", None
        )
        if not tasks:
            break
        pending = list(tasks)
        await asyncio.gather(*pending, return_exceptions=True)


async def _write_usage_row(
    app: FastAPI,
    *,
    request_id: str,
    tenant_id: uuid.UUID | None,
    api_key_id: uuid.UUID | None,
    provider: str | None,
    model: str | None,
    status: int,
    latency_ms: float,
    time_to_first_chunk_ms: float | None,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    total_tokens: int | None,
    usage_source: str | None,
    stream: bool,
    fallback_used: bool,
) -> None:
    """Persist one usage_logs row with cost; log a WARNING if the DB write fails."""
    try:
        factory = _get_or_init_session_factory(app)
        created_at = utcnow()
        async with factory() as session:
            cost_usd, price_version = await calculate_cost(
                session,
                provider=provider,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                on_date=created_at.date(),
            )
            session.add(
                UsageLog(
                    created_at=created_at,
                    request_id=request_id,
                    tenant_id=tenant_id,
                    api_key_id=api_key_id,
                    provider=provider,
                    model=model,
                    status=status,
                    latency_ms=latency_ms,
                    time_to_first_chunk_ms=time_to_first_chunk_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    usage_source=usage_source,
                    cost_usd=cost_usd,
                    price_version=price_version,
                    stream=stream,
                    fallback_used=fallback_used,
                )
            )
            await session.commit()
    except Exception as exc:
        logger.warning("Failed to write usage_logs row: %s", exc)


def schedule_usage_log(
    app: FastAPI,
    *,
    request_id: str,
    tenant_id: uuid.UUID | None,
    api_key_id: uuid.UUID | None,
    provider: str | None,
    model: str | None,
    status: int,
    latency_ms: float,
    time_to_first_chunk_ms: float | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    usage_source: str | None = None,
    stream: bool,
    fallback_used: bool,
) -> None:
    """Schedule background usage logging so DB latency never affects the /v1 response."""
    spawn_background_task(
        app,
        _write_usage_row(
            app,
            request_id=request_id,
            tenant_id=tenant_id,
            api_key_id=api_key_id,
            provider=provider,
            model=model,
            status=status,
            latency_ms=latency_ms,
            time_to_first_chunk_ms=time_to_first_chunk_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            usage_source=usage_source,
            stream=stream,
            fallback_used=fallback_used,
        ),
    )
