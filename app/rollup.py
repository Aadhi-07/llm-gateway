import asyncio
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import logging
import uuid

from sqlalchemy import case, delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models import DailyUsage, UsageLog

logger = logging.getLogger("llm_gateway")


async def rollup_day(
    session: AsyncSession,
    day: date,
    *,
    replace: bool = False,
) -> int:
    """Aggregate usage_logs for one UTC day and upsert into daily_usage.

    Idempotent: running multiple times for the same day yields identical rows.
    When replace=True (used by rebuild scripts), existing rows for that day
    are deleted first inside the same transaction.
    """
    start_dt = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    end_dt = start_dt + timedelta(days=1)

    if replace:
        await session.execute(delete(DailyUsage).where(DailyUsage.day == day))

    stmt = (
        select(
            UsageLog.tenant_id.label("tenant_id"),
            func.count(UsageLog.id).label("requests"),
            func.coalesce(
                func.sum(case((UsageLog.status >= 400, 1), else_=0)), 0
            ).label("errors"),
            func.coalesce(
                func.sum(case((UsageLog.status == 429, 1), else_=0)), 0
            ).label("rate_limited"),
            func.coalesce(
                func.sum(func.coalesce(UsageLog.prompt_tokens, 0)), 0
            ).label("prompt_tokens"),
            func.coalesce(
                func.sum(func.coalesce(UsageLog.completion_tokens, 0)), 0
            ).label("completion_tokens"),
            func.coalesce(
                func.sum(func.coalesce(UsageLog.cost_usd, 0)), 0
            ).label("cost_usd"),
        )
        .where(
            UsageLog.tenant_id.is_not(None),
            UsageLog.created_at >= start_dt,
            UsageLog.created_at < end_dt,
        )
        .group_by(UsageLog.tenant_id)
    )
    rows = (await session.execute(stmt)).all()
    if not rows:
        await session.commit()
        return 0

    values_list = [
        {
            "tenant_id": row.tenant_id,
            "day": day,
            "requests": int(row.requests),
            "errors": int(row.errors),
            "rate_limited": int(row.rate_limited),
            "prompt_tokens": int(row.prompt_tokens),
            "completion_tokens": int(row.completion_tokens),
            "cost_usd": Decimal(str(row.cost_usd or 0)),
        }
        for row in rows
    ]

    bind = session.get_bind()
    dialect_name = bind.dialect.name if bind is not None else ""
    insert_fn = pg_insert if dialect_name == "postgresql" else sqlite_insert

    upsert_stmt = insert_fn(DailyUsage).values(values_list)
    upsert_stmt = upsert_stmt.on_conflict_do_update(
        index_elements=["tenant_id", "day"],
        set_={
            "requests": upsert_stmt.excluded.requests,
            "errors": upsert_stmt.excluded.errors,
            "rate_limited": upsert_stmt.excluded.rate_limited,
            "prompt_tokens": upsert_stmt.excluded.prompt_tokens,
            "completion_tokens": upsert_stmt.excluded.completion_tokens,
            "cost_usd": upsert_stmt.excluded.cost_usd,
        },
    )
    await session.execute(upsert_stmt)
    await session.commit()
    return len(values_list)


async def rebuild_daily_usage(session: AsyncSession, days: list[date]) -> int:
    """Rebuild daily_usage from scratch for each requested UTC day."""
    total = 0
    for day in days:
        total += await rollup_day(session, day, replace=True)
    return total


async def get_tenant_monthly_spend(
    session: AsyncSession,
    tenant_id: uuid.UUID,
    *,
    today: date | None = None,
) -> Decimal:
    """Compute month-to-date spend from daily_usage (< today) + today's usage_logs."""
    utc_today = today or datetime.now(timezone.utc).date()
    month_start = utc_today.replace(day=1)
    today_start = datetime(
        utc_today.year, utc_today.month, utc_today.day, tzinfo=timezone.utc
    )

    past_stmt = select(
        func.coalesce(func.sum(DailyUsage.cost_usd), 0)
    ).where(
        DailyUsage.tenant_id == tenant_id,
        DailyUsage.day >= month_start,
        DailyUsage.day < utc_today,
    )
    past_cost = (await session.execute(past_stmt)).scalar_one()

    today_stmt = select(
        func.coalesce(func.sum(func.coalesce(UsageLog.cost_usd, 0)), 0)
    ).where(
        UsageLog.tenant_id == tenant_id,
        UsageLog.created_at >= today_start,
    )
    today_cost = (await session.execute(today_stmt)).scalar_one()

    return Decimal(str(past_cost or 0)) + Decimal(str(today_cost or 0))


async def run_daily_rollup_loop(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    interval_seconds: float = 300.0,
) -> None:
    """Periodically upsert today's daily_usage row every 5 minutes."""
    while True:
        try:
            await asyncio.sleep(interval_seconds)
            today = datetime.now(timezone.utc).date()
            async with session_factory() as session:
                await rollup_day(session, today, replace=False)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Periodic daily_usage rollup failed: %s", exc)
